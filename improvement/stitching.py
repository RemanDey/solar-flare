"""Orientation-aware fragment stitching (Improvement E, post-processing only).

Bright threads crossing a filament often split one physical structure into
several predicted components. Isotropic morphological closing (the baseline's
``close_kernel``) cannot bridge 20-40 px gaps without fattening every mask.
This module instead merges components that *look like fragments of the same
filament*: their endpoints are close AND the gap direction agrees with both
fragments' principal axes.

Algorithm per frame
-------------------
1. For each instance, estimate its principal axis (PCA of pixel coordinates),
   its two endpoints (extreme projections onto the axis), its length, and its
   mean width (area / length).
2. For every instance pair, test each endpoint pair: gap distance below
   ``max_gap`` and the gap vector within ``max_angle`` degrees of *both*
   instances' axes (undirected).
3. Union-find merge of all linked instances; optionally draw a connecting
   line between the bridged endpoints (thickness = mean fragment width) so
   the merged mask is one connected component.

Requires **no retraining** — apply to any submission pipeline via
``improvement.ensemble --stitch`` or call :func:`stitch_instances` directly.
"""

import cv2
import numpy as np


def instance_geometry(inst):
    """Principal axis, endpoints, length and width of one binary mask.

    Returns ``None`` for degenerate (<2 px) instances. The axis is undirected
    (unit vector); endpoints are the pixels with extreme projections onto it.
    """
    ys, xs = np.nonzero(inst)
    if len(xs) < 2:
        return None
    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    centroid = pts.mean(axis=0)
    centered = pts - centroid
    cov = centered.T @ centered / len(pts)
    evals, evecs = np.linalg.eigh(cov)
    axis = evecs[:, -1]  # eigenvector of the largest eigenvalue
    proj = centered @ axis
    end_a = pts[int(np.argmin(proj))]
    end_b = pts[int(np.argmax(proj))]
    length = float(proj.max() - proj.min()) + 1.0
    width = float(len(pts)) / length
    return {
        "axis": axis,
        "endpoints": (end_a, end_b),
        "length": length,
        "width": width,
    }


def _angle_ok(vec, axis, max_cos_dev):
    """True if ``vec`` is within the angular tolerance of the undirected axis."""
    n = np.linalg.norm(vec)
    if n < 1e-6:
        return True
    return abs(float(vec @ axis)) / n >= max_cos_dev


class _UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i, j):
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            self.parent[rj] = ri


def stitch_instances(instances, max_gap=40, max_angle=30.0, min_length=40,
                     draw_bridge=True):
    """Merge collinear nearby fragments into single instances.

    Parameters
    ----------
    instances : list of (H, W) uint8 binary masks
    max_gap : int
        Maximum endpoint-to-endpoint distance (pixels) to consider bridging.
    max_angle : float
        Maximum deviation (degrees) between the gap vector and each
        fragment's principal axis.
    min_length : int
        At least one fragment in a linked pair must be this long (px along
        its axis), so isolated noise blobs are not chained together.
    draw_bridge : bool
        Draw a line between bridged endpoints so the merged mask is one
        connected component (thickness = mean width of the two fragments).

    Returns
    -------
    list of (H, W) uint8 masks, ``len <= len(instances)``.
    """
    n = len(instances)
    if n < 2:
        return list(instances)

    geoms = [instance_geometry(inst) for inst in instances]
    max_cos_dev = float(np.cos(np.deg2rad(max_angle)))
    uf = _UnionFind(n)
    bridges = []  # (i, j, end_i, end_j, width)

    for i in range(n):
        gi = geoms[i]
        if gi is None:
            continue
        for j in range(i + 1, n):
            gj = geoms[j]
            if gj is None:
                continue
            if max(gi["length"], gj["length"]) < min_length:
                continue
            best = None
            for ei in gi["endpoints"]:
                for ej in gj["endpoints"]:
                    gap = ej - ei
                    d = float(np.linalg.norm(gap))
                    if d > max_gap:
                        continue
                    if not (_angle_ok(gap, gi["axis"], max_cos_dev)
                            and _angle_ok(gap, gj["axis"], max_cos_dev)):
                        continue
                    if best is None or d < best[0]:
                        best = (d, ei, ej)
            if best is not None:
                uf.union(i, j)
                width = 0.5 * (gi["width"] + gj["width"])
                bridges.append((best[1], best[2], width))

    groups = {}
    for i in range(n):
        groups.setdefault(uf.find(i), []).append(i)
    if len(groups) == n:  # nothing linked
        return list(instances)

    merged = []
    member_root = {i: uf.find(i) for i in range(n)}
    bridge_lookup = {}
    for ei, ej, width in bridges:
        # A bridge belongs to the group of any instance containing endpoint ei.
        for i in range(n):
            if instances[i][int(ei[1]), int(ei[0])]:
                bridge_lookup.setdefault(member_root[i], []).append((ei, ej, width))
                break
    for root, members in groups.items():
        out = np.zeros_like(instances[0])
        for m in members:
            out |= instances[m]
        if draw_bridge:
            for ei, ej, width in bridge_lookup.get(root, []):
                thickness = int(np.clip(round(width), 3, 15))
                cv2.line(out, tuple(np.round(ei).astype(int)),
                         tuple(np.round(ej).astype(int)), 1, thickness)
        merged.append(out)
    return merged
