"""Per-GONG-station threshold calibration (Improvement H, no retraining).

Each test frame's filename ends in a station code (``Bh``, ``Lh``, ``Ch``,
``Th``, ``Uh``, ``Mh``, ...), and stations differ systematically in contrast
and noise. Instead of one global threshold (or purely per-image Otsu), this
module sweeps a threshold grid on the *validation* split, grouped by station,
and stores the best threshold per station as JSON. At inference time
:class:`StationThresholds` looks up the threshold from the frame's filename,
falling back to the global best (or Otsu) for unseen stations.

How to run
----------
Calibrate (writes ``improvement/station_thresholds.json``)::

    python -m improvement.station_threshold --ckpt runs/unet_r34/best.pt

Then use it for submission generation::

    python -m improvement.ensemble --ckpts runs/unet_r34/best.pt \\
        --thr station --station-json improvement/station_thresholds.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from src.config import TRAIN_IMAGES, TRAIN_JSON
from src.dataset import anns_to_mask, load_coco, read_gray, split_by_file
from src.infer import build_predictor, load_model
from src.model import get_device

DEFAULT_JSON = Path(__file__).parent / "station_thresholds.json"
GLOBAL_KEY = "_global"


def station_of(stem):
    """Station code from an image stem, e.g. '20220714185352Th' -> 'Th'."""
    return stem[-2:]


class StationThresholds:
    """Lookup of calibrated thresholds by station code.

    ``get(stem)`` returns the station's threshold, or the calibrated global
    threshold, or ``default`` when the JSON has neither.
    """

    def __init__(self, path=DEFAULT_JSON, default=0.5):
        self.table = json.loads(Path(path).read_text())
        self.default = default

    def get(self, stem):
        return float(self.table.get(station_of(stem),
                                    self.table.get(GLOBAL_KEY, self.default)))


def _frame_dice(binary, gt, eps=1.0):
    inter = float((binary & gt).sum())
    return (2 * inter + eps) / (float(binary.sum()) + float(gt.sum()) + eps)


def calibrate(ckpt, out_path=DEFAULT_JSON, thr_grid=None, min_area=60,
              max_frames_per_station=None, config_path=None):
    """Sweep thresholds on the validation split, grouped by station.

    For each held-out observation the probability map is predicted once, then
    every candidate threshold is scored as frame-level Dice against each
    annotator pass (averaged). Small components below ``min_area`` are
    removed to match the submission pipeline. Results are written as
    ``{station: best_thr, "_global": best_thr}``.
    """
    from scipy.ndimage import label

    thr_grid = thr_grid or [round(t, 2) for t in np.arange(0.35, 0.71, 0.05)]
    device = get_device()
    model, cfg = load_model(ckpt, device, config_path)
    predictor = build_predictor(model, cfg, device)

    samples, file_names = load_coco(TRAIN_JSON)
    _, val_samples, val_files = split_by_file(samples, file_names, cfg.val_frac)
    passes_by_file = {}
    for s in val_samples:
        passes_by_file.setdefault(s["file_name"], []).append(s["anns"])

    # scores[station][thr] -> list of frame Dice values
    scores = {}
    per_station_count = {}
    for fi, (file_name, passes) in enumerate(sorted(passes_by_file.items()), 1):
        stem = Path(file_name).stem
        st = station_of(stem)
        if (max_frames_per_station
                and per_station_count.get(st, 0) >= max_frames_per_station):
            continue
        per_station_count[st] = per_station_count.get(st, 0) + 1

        img = read_gray(TRAIN_IMAGES / file_name)
        prob = predictor(img)
        gts = [anns_to_mask(anns).astype(bool) for anns in passes]
        for thr in thr_grid:
            binary = prob > thr
            if min_area > 1:
                lbl, n = label(binary)
                if n:
                    areas = np.bincount(lbl.ravel())
                    keep = areas >= min_area
                    keep[0] = False
                    binary = keep[lbl]
            d = float(np.mean([_frame_dice(binary, gt) for gt in gts]))
            scores.setdefault(st, {}).setdefault(thr, []).append(d)
        print(f"[{fi}/{len(passes_by_file)}] {stem} ({st})", flush=True)

    result = {}
    all_by_thr = {}
    for st, by_thr in sorted(scores.items()):
        means = {thr: float(np.mean(v)) for thr, v in by_thr.items()}
        best = max(means, key=means.get)
        result[st] = best
        print(f"station {st}: best thr {best} (dice {means[best]:.4f}, "
              f"{len(by_thr[best])} frames)")
        for thr, v in by_thr.items():
            all_by_thr.setdefault(thr, []).extend(v)
    global_means = {thr: float(np.mean(v)) for thr, v in all_by_thr.items()}
    result[GLOBAL_KEY] = max(global_means, key=global_means.get)
    print(f"global: best thr {result[GLOBAL_KEY]}")

    Path(out_path).write_text(json.dumps(result, indent=2, sort_keys=True))
    print(f"wrote {out_path}")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/unet_r34/best.pt")
    ap.add_argument("--config", default=None, help="override config (else use ckpt's)")
    ap.add_argument("--out", default=str(DEFAULT_JSON))
    ap.add_argument("--min-area", type=int, default=60)
    ap.add_argument("--max-frames-per-station", type=int, default=None,
                    help="cap validation frames per station (speed)")
    args = ap.parse_args()
    calibrate(args.ckpt, out_path=args.out, min_area=args.min_area,
              max_frames_per_station=args.max_frames_per_station,
              config_path=args.config)


if __name__ == "__main__":
    main()
