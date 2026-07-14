"""Full-frame validation: mean Dice + instance-matching statistics.

Runs (config-driven) inference on the held-out validation observations and
reports key segmentation metrics per annotated sample:

* **Frame Dice** -- overlap between the union of predicted instances and
  the union of ground-truth filaments.
* **Fragmentation** -- ground-truth instances touched by >1 predicted
  instance (a single filament split into disjoint fragments).
* **Merge / oversegmentation** -- predicted instances touching >1
  ground-truth instance.
* **Missed / spurious** -- ground-truth or predicted instances with zero
  overlap to the other side.

Usage::

    python -m src.evaluate --ckpt runs/unet_r34/best.pt
    python -m src.evaluate --ckpt runs/unet_r34/best.pt --thr 0.55
    python -m src.evaluate --ckpt runs/unet_r34/best.pt --thr otsu --close-kernel 5
"""

import argparse
import json

import numpy as np

from .config import Config, TRAIN_JSON, TRAIN_IMAGES
from .dataset import anns_to_mask, load_coco, read_gray, split_by_file
from .infer import PostProcessor, build_predictor, load_model
from .model import get_device


def frame_dice(pred, gt, eps=1e-6):
    inter = np.logical_and(pred, gt).sum()
    return (2 * inter + eps) / (pred.sum() + gt.sum() + eps)


def match_stats(pred_instances, gt_masks, iou_thr=0.1):
    """Count correspondences between predicted and GT instances.

    A prediction 'touches' a GT filament when their IoU exceeds iou_thr.
    Returns counts: predictions touching k GT (many-to-one merge when k>1)
    and GT touched by k predictions (fragmentation when k>1).
    """
    pred_touch = [0] * len(pred_instances)
    gt_touch = [0] * len(gt_masks)
    for i, p in enumerate(pred_instances):
        ps = p.sum()
        for j, g in enumerate(gt_masks):
            inter = np.logical_and(p, g).sum()
            if inter == 0:
                continue
            iou = inter / (ps + g.sum() - inter)
            if iou > iou_thr:
                pred_touch[i] += 1
                gt_touch[j] += 1
    return pred_touch, gt_touch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/unet_r34/best.pt")
    ap.add_argument("--config", default=None)
    ap.add_argument("--thr", type=float, default=None)
    ap.add_argument("--min-area", type=int, default=None)
    ap.add_argument("--close-kernel", type=int, default=None)
    ap.add_argument("--val-frac", type=float, default=None)
    ap.add_argument("--limit", type=int, default=0, help="cap #val samples (0 = all)")
    args = ap.parse_args()

    device = get_device()
    model, cfg = load_model(args.ckpt, device, args.config)
    if args.thr is not None:
        cfg.postprocess.threshold = args.thr
    if args.min_area is not None:
        cfg.postprocess.min_area = args.min_area
    if args.close_kernel is not None:
        cfg.postprocess.close_kernel = args.close_kernel
    if args.val_frac is not None:
        cfg.val_frac = args.val_frac

    predictor = build_predictor(model, cfg, device)
    post = PostProcessor(cfg.postprocess)

    samples, file_names = load_coco(TRAIN_JSON)
    _, val_samples, _ = split_by_file(samples, file_names, cfg.val_frac)
    if args.limit:
        val_samples = val_samples[: args.limit]
    print(f"evaluating {len(val_samples)} annotated val samples "
          f"(thr={cfg.postprocess.threshold}, min_area={cfg.postprocess.min_area})")

    dices, frag, merged, missed, spurious = [], 0, 0, 0, 0
    prob_cache = {}
    for k, s in enumerate(val_samples, 1):
        if s["file_name"] not in prob_cache:
            img = read_gray(TRAIN_IMAGES / s["file_name"])
            prob_cache[s["file_name"]] = predictor(img)
            if len(prob_cache) > 4:
                prob_cache.pop(next(iter(prob_cache)))
        prob = prob_cache[s["file_name"]]
        instances = post(prob, read_gray(TRAIN_IMAGES / s["file_name"]))
        gt_masks = [anns_to_mask([a]) for a in s["anns"]]
        pred_union = np.zeros(prob.shape, dtype=bool)
        for m in instances:
            pred_union |= m.astype(bool)
        gt_union = np.zeros_like(pred_union)
        for m in gt_masks:
            gt_union |= m.astype(bool)
        d = frame_dice(pred_union, gt_union)
        dices.append(d)
        pt, gt_t = match_stats(instances, gt_masks)
        merged += sum(1 for c in pt if c > 1)
        spurious += sum(1 for c in pt if c == 0)
        frag += sum(1 for c in gt_t if c > 1)
        missed += sum(1 for c in gt_t if c == 0)
        print(f"[{k}/{len(val_samples)}] {s['id']}: dice {d:.3f} "
              f"({len(instances)} pred / {len(gt_masks)} gt)", flush=True)

    report = {
        "mean_dice": float(np.mean(dices)),
        "median_dice": float(np.median(dices)),
        "p25_dice": float(np.percentile(dices, 25)),
        "n_samples": len(dices),
        "fragmented_gt": frag,
        "merged_preds": merged,
        "missed_gt": missed,
        "spurious_preds": spurious,
        "params": {"thr": cfg.postprocess.threshold, "min_area": cfg.postprocess.min_area,
                   "close_kernel": cfg.postprocess.close_kernel},
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
