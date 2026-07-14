"""Full-frame inference, post-processing, and submission generation.

Usage::

    python -m src.infer                                         # default checkpoint
    python -m src.infer --ckpt runs/unet_r34/best.pt --out submission.csv
    python -m src.infer --ckpt runs/unet_r34/best.pt --config other_cfg.yaml
    python -m src.infer --ckpt runs/unet_r34/best.pt --thr otsu  # adaptive threshold

Pipeline per 2048x2048 test frame
----------------------------------
   1. **Sliding-window prediction** -- overlapping tiles are fed to the
      model; predictions are blended with a Hann window to avoid seam
      artifacts. Optionally wrapped in:

      * :class:`TTAWrapper` -- test-time augmentation averaging
        (rot90, fliplr, etc.)
      * :class:`MultiScalePredictor` -- runs at multiple resolutions
        and averages the probability maps

   2. **Adaptive thresholding** (optional) -- when ``Config.postprocess.
      threshold='otsu'``, the per-image threshold is computed via Otsu's
      method on the probability distribution *within the solar disk only*,
      adapting to station-specific contrast levels.

   3. **CRF refinement** (optional) -- :func:`crf_refine` calls
      DenseCRF to sharpen boundaries using image pixel affinities.

   4. **Instance extraction** -- connected components on a morphologically
      closed version of the binary mask. Small components (below
      ``min_area``) are dropped. Each instance is encoded as COCO RLE
      for the submission CSV.

All parameters come from the checkpoint's embedded Config (falling back to the
``--config`` file / CLI), so inference matches the training configuration.
"""

import argparse
import csv
import dataclasses
from pathlib import Path

import cv2
import numpy as np
import torch
from pycocotools import mask as mask_utils

from .config import Config, TEST_IMAGES
from .dataset import IMG_SIZE, merge_overlaps, normalize, read_gray
from .model import build_model, get_device
from .refiner import refine_instances


def _otsu_threshold(prob):
    """Otsu threshold computed on the solar disk region only.

    GONG stations have different contrast/noise levels, so a fixed threshold
    over-segments some frames and under-segments others. Computing Otsu on the
    model's probability distribution *within the solar disk* adapts per image.
    """
    from skimage.filters import threshold_otsu
    h, w = prob.shape
    cy, cx = h // 2, w // 2
    radius = 1036  # solar disk radius in pixels
    Y, X = np.ogrid[:h, :w]
    disk_mask = (X - cx) ** 2 + (Y - cy) ** 2 <= radius ** 2
    prob_disk = prob[disk_mask]
    if prob_disk.max() - prob_disk.min() < 0.01:
        return 0.5
    return float(threshold_otsu(prob_disk))


# --- TTA registry: (apply, inverse) on a 2D uint8/float array ----------------
def _tta_rot90(x, k=1):
    return np.rot90(x, k).copy()


def _tta_rot90_inv(x, k=1):
    return np.rot90(x, -k).copy()


def _tta_fliplr(x):
    return np.fliplr(x).copy()


def _tta_fliplr_inv(x):
    return np.fliplr(x).copy()


def _tta_flipud(x):
    return np.flipud(x).copy()


def _tta_flipud_inv(x):
    return np.flipud(x).copy()


TTA = {
    "rot90": (_tta_rot90, _tta_rot90_inv),
    "rot180": (lambda x: _tta_rot90(x, 2), lambda x: _tta_rot90_inv(x, 2)),
    "fliplr": (_tta_fliplr, _tta_fliplr_inv),
    "flipud": (_tta_flipud, _tta_flipud_inv),
}


# --- Post-processing registry ------------------------------------------------
POSTPROCS = {}


def _register_postproc(name):
    def deco(fn):
        POSTPROCS[name] = fn
        return fn
    return deco


@_register_postproc("connected_components")
def _postproc_cc(prob, img_u8, cfg):
    binary = (prob > cfg.threshold).astype(np.uint8)
    if cfg.close_kernel > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.close_kernel, cfg.close_kernel))
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)
    else:
        closed = binary
    n, labels = cv2.connectedComponents(closed, connectivity=8)
    instances = []
    for lbl in range(1, n):
        inst = ((labels == lbl) & (binary > 0)).astype(np.uint8)
        if inst.sum() >= cfg.min_area:
            instances.append(inst)
    return instances


def crf_refine(prob, img_u8, cfg):
    """DenseCRF to sharpen the probability map using image pixels.

    ``pydensecrf`` is a declared hard dependency; imported lazily so the rest
    of the pipeline still works in environments where it is not built.
    """
    from pydensecrf.densecrf import DenseCRF2D
    from pydensecrf.utils import unary_from_softmax

    h, w = prob.shape
    probs = np.stack([1.0 - prob, prob], axis=0).astype(np.float32)  # (2, H, W)
    u = unary_from_softmax(probs)
    d = DenseCRF2D(w, h, 2)
    d.setUnaryEnergy(u)
    d.addPairwiseGaussian(sxy=(3, 3), compat=3)
    img3 = np.stack([img_u8, img_u8, img_u8]).astype(np.uint8)  # (3, H, W)
    d.addPairwiseBilateral(sxy=(80, 80), srgb=13, rgbim=img3, compat=10)
    q = d.inference(5)
    return np.array(q)[1].reshape(h, w).astype(np.float32)


class PostProcessor:
    """Convert a probability map into a list of binary instance masks.

    Steps:
        1. Resolve adaptive threshold (``"otsu"`` -> float) if needed.
        2. Optionally run DenseCRF refinement.
        3. Threshold, close, connected components.

    Parameters
    ----------
    cfg : PostProcessConfig
    """

    def __init__(self, cfg):
        self.cfg = cfg

    def __call__(self, prob, img_u8):
        cfg = self.cfg
        if cfg.threshold == "otsu":
            cfg = dataclasses.replace(cfg, threshold=_otsu_threshold(prob))
        if cfg.refine == "crf":
            prob = crf_refine(prob, img_u8, cfg)
        instances = _postproc_cc(prob, img_u8, cfg)
        # IoU-based merging of overlapping instances
        if len(instances) > 1 and cfg.merge_iou_threshold > 0:
            inst_arr = np.stack(instances, axis=0)
            merged = merge_overlaps(inst_arr, iou_thresh=cfg.merge_iou_threshold)
            instances = [merged[i] for i in range(merged.shape[0])]
        return instances


# --- Sliding-window prediction ----------------------------------------------
def make_blend_window(tile):
    """2D Hann-like weight so overlapping tile predictions blend smoothly."""
    w = np.hanning(tile).astype(np.float32) + 1e-2
    return np.outer(w, w)


@torch.no_grad()
def predict_full(model, img_u8, device, tile=512, overlap=256, batch_size=8):
    """Sliding-window probability map for one frame of any size >= tile."""
    h, w = img_u8.shape
    x = normalize(img_u8)
    step = tile - overlap
    starts_y = list(range(0, h - tile + 1, step))
    starts_x = list(range(0, w - tile + 1, step))
    if starts_y[-1] != h - tile:
        starts_y.append(h - tile)
    if starts_x[-1] != w - tile:
        starts_x.append(w - tile)

    prob = np.zeros((h, w), np.float32)
    weight = np.zeros((h, w), np.float32)
    win = make_blend_window(tile)

    coords = [(y0, x0) for y0 in starts_y for x0 in starts_x]
    for i in range(0, len(coords), batch_size):
        chunk = coords[i:i + batch_size]
        batch = np.stack([x[y0:y0 + tile, x0:x0 + tile] for y0, x0 in chunk])
        t = torch.from_numpy(batch)[:, None].to(device)
        p = torch.sigmoid(model(t)).squeeze(1).float().cpu().numpy()
        for (y0, x0), pm in zip(chunk, p):
            prob[y0:y0 + tile, x0:x0 + tile] += pm * win
            weight[y0:y0 + tile, x0:x0 + tile] += win
    return prob / np.maximum(weight, 1e-6)


class TTAWrapper:
    """Average model predictions over a set of geometric test-time transforms.

    Each transform in ``transforms`` is applied to the input image before
    prediction, then inverted on the probability map before averaging.

    Parameters
    ----------
    model : nn.Module
    transforms : list[str]
        Names of transforms in :data:`TTA` (e.g. ``["rot90", "fliplr"]``).
    device : torch.device
    **sw_kwargs
        Passed to :func:`predict_full` (tile, overlap, batch_size).
    """

    def __init__(self, model, transforms, device, **sw_kwargs):
        self.model = model
        self.transforms = transforms
        self.device = device
        self.sw_kwargs = sw_kwargs

    @torch.no_grad()
    def __call__(self, img_u8):
        probs = []
        for name in self.transforms:
            apply, inverse = TTA[name]
            prob = predict_full(self.model, apply(img_u8), self.device, **self.sw_kwargs)
            probs.append(inverse(prob))
        return np.mean(probs, axis=0)


class MultiScalePredictor:
    """Average a model's predictions across several image resolutions.

    The input image is resized to each scale, the (possibly TTA-wrapped)
    predictor is called, and the probability map is resized back to the
    original dimensions before averaging.

    .. warning::

       Scales like ``[1.0, 0.5]`` can **degrade** performance on this dataset
       because thin filament barbs (2-3 px) become invisible at 0.5x and the
       averaged prediction dilutes confidence on fine structures. Prefer
       tighter ranges like ``[0.9, 1.0, 1.1]``.

    Parameters
    ----------
    predictor : callable
        A function ``img_u8 -> prob_map`` (e.g. a :class:`TTAWrapper`).
    scales : tuple[float]
        Resizing factors to average over.
    """

    def __init__(self, predictor, scales=(1.0, 0.5)):
        self.predictor = predictor
        self.scales = scales

    @torch.no_grad()
    def __call__(self, img_u8):
        h, w = img_u8.shape
        probs = []
        for s in self.scales:
            if s == 1.0:
                probs.append(self.predictor(img_u8))
            else:
                scaled = cv2.resize(img_u8, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
                prob = self.predictor(scaled)
                probs.append(cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR))
        return np.mean(probs, axis=0)


def build_predictor(model, cfg, device):
    sw_kwargs = dict(tile=cfg.inference.tile, overlap=cfg.inference.overlap,
                     batch_size=cfg.inference.batch_size)
    if cfg.inference.tta:
        predictor = TTAWrapper(model, cfg.inference.tta_transforms, device, **sw_kwargs)
    else:
        def base(img_u8):
            return predict_full(model, img_u8, device, **sw_kwargs)
        predictor = base
    if cfg.inference.multi_scale and len(cfg.inference.scales) > 1:
        predictor = MultiScalePredictor(predictor, tuple(cfg.inference.scales))
    return predictor


def encode_rle(inst_mask):
    """Binary instance mask -> COCO RLE counts string."""
    rle = mask_utils.encode(np.asfortranarray(inst_mask))
    return rle["counts"].decode("ascii")


def load_refiner(ckpt_path, device):
    """Load a trained CropUNet refiner checkpoint."""
    from .refiner import CropUNet
    model = CropUNet(in_channels=3)
    state = torch.load(ckpt_path, map_location="cpu")
    # Strip 'module.' prefix from DDP checkpoints
    if any(k.startswith("module.") for k in state):
        state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval().to(device)
    return model


def load_model(ckpt_path, device, config_path=None):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if "config" in ckpt and ckpt["config"]:
        cfg = Config.from_dict(ckpt["config"])
    elif config_path:
        cfg = Config.from_yaml(config_path)
    else:
        cfg = Config()
    model = build_model(cfg.model)
    model.load_state_dict(ckpt["model"])
    model.eval().to(device)
    return model, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/unet_r34/best.pt")
    ap.add_argument("--config", default=None, help="override config (else use ckpt's)")
    ap.add_argument("--images", default=str(TEST_IMAGES))
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--thr", type=float, default=None)
    ap.add_argument("--min-area", type=int, default=None)
    ap.add_argument("--close-kernel", type=int, default=None)
    ap.add_argument("--tile", type=int, default=None)
    ap.add_argument("--overlap", type=int, default=None)
    ap.add_argument("--tta", type=lambda s: s.lower() == "true", default=None)
    ap.add_argument("--multi-scale", type=lambda s: s.lower() == "true", default=None)
    ap.add_argument("--refine", default=None)
    args = ap.parse_args()

    device = get_device()
    model, cfg = load_model(args.ckpt, device, args.config)

    # CLI post-processing / inference overrides
    if args.thr is not None:
        cfg.postprocess.threshold = args.thr
    if args.min_area is not None:
        cfg.postprocess.min_area = args.min_area
    if args.close_kernel is not None:
        cfg.postprocess.close_kernel = args.close_kernel
    if args.tile is not None:
        cfg.inference.tile = args.tile
    if args.overlap is not None:
        cfg.inference.overlap = args.overlap
    if args.tta is not None:
        cfg.inference.tta = args.tta
    if args.multi_scale is not None:
        cfg.inference.multi_scale = args.multi_scale
    if args.refine is not None:
        cfg.postprocess.refine = args.refine

    predictor = build_predictor(model, cfg, device)
    post = PostProcessor(cfg.postprocess)

    # Load refiner if configured
    refiner = None
    if cfg.postprocess.refine == "crop_unet":
        ckpt = cfg.postprocess.refine_ckpt
        if Path(ckpt).exists():
            refiner = load_refiner(ckpt, device)
            print(f"  Loaded refiner from {ckpt}")
        else:
            print(f"  WARNING: refiner checkpoint {ckpt} not found, skipping refiner")

    image_paths = sorted(Path(args.images).glob("*.jpeg"))
    print(f"{len(image_paths)} test frames, device {device}, "
          f"tta={cfg.inference.tta} ms={cfg.inference.multi_scale} refine={cfg.postprocess.refine}")

    rows = []
    for i, path in enumerate(image_paths, 1):
        img = read_gray(path)
        prob = predictor(img)
        instances = post(prob, img)
        # Crop-UNet refinement stage
        if refiner is not None and len(instances) > 0:
            inst_arr = np.stack(instances, axis=0)
            refined = refine_instances(
                prob, inst_arr, img, refiner, device,
                crop_size=cfg.postprocess.refine_crop_size,
                context=cfg.postprocess.refine_context,
                threshold=cfg.postprocess.refine_threshold,
            )
            instances = [refined[i] for i in range(refined.shape[0])]
        stem = path.stem
        for j, inst in enumerate(instances, 1):
            rows.append((f"{stem}_{j}", encode_rle(inst)))
        print(f"[{i}/{len(image_paths)}] {stem}: {len(instances)} filaments", flush=True)

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filament_id", "segmentation_rle"])
        w.writerows(rows)
    print(f"wrote {len(rows)} predictions -> {args.out}")


if __name__ == "__main__":
    main()
