"""Photometric preprocessing for H-alpha frames (Improvement I).

H-alpha disks are limb-darkened: the quiet-sun background is brighter at disk
center than near the limb. Because "filament" is defined as *darker than the
local background*, a fixed intensity notion of "dark" means different things
at different disk radii — a classic cause of missed limb filaments.

Two corrections are provided (composable):

``flatten``
    Fits a radial median-brightness profile inside the solar disk and divides
    it out, so the quiet-sun background has the same brightness at every
    radius. Off-disk pixels are left untouched.

``clahe``
    Contrast-Limited Adaptive Histogram Equalization applied to the disk
    region only, boosting local contrast of faint filaments without
    amplifying off-disk noise.

How to run
----------
Not executed directly. Used via ``build_preprocess()``:

* training: ``python -m improvement.train_improved --preprocess flatten``
* inference: ``python -m improvement.ensemble --preprocess flatten ...``

The same mode **must** be used at train and inference time.
"""

import cv2
import numpy as np

# Disk geometry shared with src.infer._otsu_threshold (2048x2048 GONG frames).
DISK_RADIUS = 1036


def disk_mask(h, w, radius=DISK_RADIUS):
    """Boolean mask of the solar disk (centered circle of ``radius`` px)."""
    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    return (X - cx) ** 2 + (Y - cy) ** 2 <= radius ** 2


def _radius_map(h, w):
    """Per-pixel distance to frame center, in pixels (float32)."""
    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    return np.sqrt((X - cx) ** 2 + (Y - cy) ** 2).astype(np.float32)


def fit_radial_profile(img_u8, n_bins=128, radius=DISK_RADIUS):
    """Median brightness as a function of disk radius.

    Uses the median (not mean) per radial bin so dark filaments and bright
    plage, which are minority pixels at any radius, do not bias the fitted
    quiet-sun background level.

    Returns
    -------
    bin_centers : (n_bins,) float32 array of radii in pixels
    profile : (n_bins,) float32 array of median intensities per bin
    """
    h, w = img_u8.shape
    r = _radius_map(h, w)
    inside = r <= radius
    edges = np.linspace(0, radius, n_bins + 1)
    idx = np.clip(np.digitize(r[inside], edges) - 1, 0, n_bins - 1)
    vals = img_u8[inside].astype(np.float32)
    profile = np.empty(n_bins, np.float32)
    for b in range(n_bins):
        sel = vals[idx == b]
        profile[b] = np.median(sel) if sel.size else np.nan
    # Fill empty bins (possible at r=0 with few pixels) by neighbor interpolation.
    nans = np.isnan(profile)
    if nans.any():
        good = np.where(~nans)[0]
        profile[nans] = np.interp(np.where(nans)[0], good, profile[good])
    # Light smoothing so per-bin noise does not imprint rings on the output.
    kernel = np.ones(7, np.float32) / 7.0
    profile = np.convolve(profile, kernel, mode="same")
    return (edges[:-1] + edges[1:]) / 2.0, profile


def flatten_limb(img_u8, n_bins=128, radius=DISK_RADIUS, max_gain=2.0):
    """Divide out the radial brightness profile inside the solar disk.

    The gain at each pixel is ``center_level / profile(r)``, clipped to
    ``[1/max_gain, max_gain]`` so noisy limb bins cannot blow up. The disk
    center level is preserved, keeping the output in a familiar intensity
    range; off-disk pixels are returned unchanged.
    """
    h, w = img_u8.shape
    centers, profile = fit_radial_profile(img_u8, n_bins=n_bins, radius=radius)
    center_level = float(np.median(profile[: max(1, n_bins // 8)]))
    r = _radius_map(h, w)
    prof_at_r = np.interp(r.ravel(), centers, profile).reshape(h, w)
    gain = center_level / np.maximum(prof_at_r, 1.0)
    gain = np.clip(gain, 1.0 / max_gain, max_gain)
    out = img_u8.astype(np.float32)
    inside = r <= radius
    out[inside] *= gain[inside]
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_clahe(img_u8, clip=2.0, grid=8, radius=DISK_RADIUS):
    """CLAHE on the disk region only; off-disk pixels are kept as-is."""
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
    eq = clahe.apply(img_u8)
    out = img_u8.copy()
    inside = disk_mask(*img_u8.shape, radius=radius)
    out[inside] = eq[inside]
    return out


PREPROCESS_MODES = ("none", "flatten", "clahe", "flatten+clahe")


def build_preprocess(mode):
    """Compose a preprocessing callable ``img_u8 -> img_u8`` from a mode name.

    Returns ``None`` for ``"none"``/empty so callers can skip the step.
    """
    if not mode or mode == "none":
        return None
    if mode not in PREPROCESS_MODES:
        raise ValueError(f"unknown preprocess mode '{mode}'. choose from {PREPROCESS_MODES}")
    steps = []
    if "flatten" in mode:
        steps.append(flatten_limb)
    if "clahe" in mode:
        steps.append(apply_clahe)

    def pipeline(img_u8):
        for fn in steps:
            img_u8 = fn(img_u8)
        return img_u8

    return pipeline
