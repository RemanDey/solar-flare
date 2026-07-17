"""Generate a single self-contained Kaggle notebook for the improvement package.

Bundles ``src/``, ``configs/`` and ``improvement/`` into ``%%writefile`` cells
(the same approach as the repo-root ``build_notebook.py``, which is left
untouched) and appends ready-to-run training / calibration / inference cells
for the improved pipeline (spine aux head + EMA, soft labels, refiner,
station thresholds, ensemble + stitching).

How to run (from the repo root)::

    python improvement/build_kaggle_notebook.py

Output: ``improvement/kaggle_improvement_training.ipynb`` — upload it to
Kaggle with the ``filament-segmentation-2026`` competition dataset attached.
"""

import glob
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "kaggle_improvement_training.ipynb"

# The competition dataset mounts under different prefixes depending on how it
# was attached, so the notebook's config.py probes the known candidates.
KAGGLE_DATA_ROOT_SNIPPET = """\
_DATA_CANDIDATES = [
    Path('/kaggle/input/competitions/filament-segmentation-2026/MAGFiLO_1.0_Kaggle_2026'),
    Path('/kaggle/input/filament-segmentation-2026/MAGFiLO_1.0_Kaggle_2026'),
    Path('MAGFiLO_1.0_Kaggle_2026'),
]
DATA_ROOT = next((p for p in _DATA_CANDIDATES if p.exists()), _DATA_CANDIDATES[0])"""


def code_cell(content):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in content.split("\n")],
    }


def md_cell(content):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in content.split("\n")],
    }


def writefile_cell(rel_path, content):
    return code_cell(f"%%writefile {rel_path}\n" + content)


def patch_config_for_kaggle(content):
    """Point DATA_ROOT at the mounted competition dataset."""
    content = re.sub(
        r"DATA_ROOT = .*",
        KAGGLE_DATA_ROOT_SNIPPET.replace("\\", r"\\"),
        content,
    )
    content = re.sub(
        r"TRAIN_JSON = .*",
        "TRAIN_JSON = DATA_ROOT / 'train' / 'MAGFiLO_1.0_Annotations_kaggle2026_train.json'",
        content,
    )
    return content


def main():
    cells = [
        md_cell(
            "# Solar Filament Segmentation — Improvement Package (Kaggle Training)\n"
            "\n"
            "Self-contained notebook for the `improvement/` pipeline:\n"
            "\n"
            "| Improvement | Module | Flag |\n"
            "|---|---|---|\n"
            "| (B) spine auxiliary head | `improvement/spine.py` | `--spine --spine-weight 0.3` |\n"
            "| (C) probability ensemble | `improvement/ensemble.py` | `--ckpts a.pt b.pt ...` |\n"
            "| (D) consensus soft labels | `improvement/soft_labels.py` | `--soft-labels` |\n"
            "| (E) fragment stitching | `improvement/stitching.py` | `--stitch` |\n"
            "| (F) EMA of weights | `improvement/ema.py` | `--ema-decay 0.999` |\n"
            "| (H) per-station thresholds | `improvement/station_threshold.py` | `--thr station` |\n"
            "| (I) limb-darkening flattening | `improvement/preprocess.py` | `--preprocess flatten` |\n"
            "\n"
            "**Setup:** attach the `filament-segmentation-2026` competition dataset "
            "and enable a GPU accelerator. All code cells below unpack the repo "
            "into `/kaggle/working`, then the final cells train and build the "
            "submission CSV."
        ),
        code_cell(
            "# Do NOT reinstall torch/torchvision: Kaggle's preinstalled build\n"
            "# supports the P100 (sm_60); newer PyPI builds dropped it.\n"
            "!pip install -q pycocotools segmentation-models-pytorch torchmetrics"
        ),
        code_cell(
            "import os\n"
            "os.makedirs('src', exist_ok=True)\n"
            "os.makedirs('configs', exist_ok=True)\n"
            "os.makedirs('improvement', exist_ok=True)"
        ),
    ]

    # --- src/ (with Kaggle data paths) -----------------------------------
    cells.append(md_cell("## Unpack `src/` (baseline pipeline)"))
    for path in sorted(glob.glob(str(REPO / "src" / "*.py"))):
        rel = f"src/{Path(path).name}"
        content = Path(path).read_text(encoding="utf-8")
        if rel == "src/config.py":
            content = patch_config_for_kaggle(content)
        cells.append(writefile_cell(rel, content))

    # --- configs/ ---------------------------------------------------------
    cells.append(md_cell("## Unpack `configs/`"))
    for path in sorted(glob.glob(str(REPO / "configs" / "*.yaml"))):
        rel = f"configs/{Path(path).name}"
        cells.append(writefile_cell(rel, Path(path).read_text(encoding="utf-8")))

    # --- improvement/ -----------------------------------------------------
    cells.append(md_cell("## Unpack `improvement/` (this package)"))
    skip = {Path(__file__).name}
    for path in sorted(glob.glob(str(REPO / "improvement" / "*.py"))):
        name = Path(path).name
        if name in skip:
            continue
        rel = f"improvement/{name}"
        cells.append(writefile_cell(rel, Path(path).read_text(encoding="utf-8")))

    # --- run cells ---------------------------------------------------------
    cells += [
        md_cell(
            "## 1. Train — spine auxiliary head + EMA (session 1, ~9-10 h)\n"
            "\n"
            "`configs/unetpp_t4.yaml` is tuned for the T4 with `--amp`: fp16 "
            "frees enough memory for batch 4 (drop to `--batch-size 2` if it "
            "OOMs). If the 12 h session limit kills the run, restart with "
            "`--resume runs/unetpp_spine_t4/last.pt`."
        ),
        code_cell(
            "!python -m improvement.train_improved --config configs/unetpp_t4.yaml \\\n"
            "    --name unetpp_spine_t4 --epochs 80 --ema-decay 0.999 \\\n"
            "    --spine --spine-weight 0.3 --workers 2 --amp"
        ),
        md_cell(
            "## 2. Train — consensus soft labels variant (session 2)\n"
            "\n"
            "Second, architecturally different ensemble member. Mutually "
            "exclusive with `--spine`. Run this in a *separate* session "
            "(comment out cell 1 there), then ensemble both checkpoints in "
            "step 5."
        ),
        code_cell(
            "# !python -m improvement.train_improved --config configs/unet_resnet34.yaml \\\n"
            "#     --name unet_soft_ema --epochs 60 --ema-decay 0.999 \\\n"
            "#     --soft-labels --workers 2 --amp"
        ),
        md_cell(
            "## 3. (Optional) Train the CropUNet refiner (Improvement A, code in `src/`)"
        ),
        code_cell(
            "# !python -m src.train --train-refiner --refiner-epochs 8 --refiner-out runs/refiner"
        ),
        md_cell(
            "## 4. Calibrate per-station thresholds (Improvement H)\n"
            "\n"
            "Sweeps thresholds on the validation split and writes "
            "`improvement/station_thresholds.json`, consumed by `--thr station` below."
        ),
        code_cell(
            "!python -m improvement.station_threshold --ckpt runs/unetpp_spine_t4/best.pt"
        ),
        md_cell(
            "## 5. Inference & submission\n"
            "\n"
            "`improvement.ensemble` is the universal inference entry point: it "
            "slices the filament channel of spine checkpoints, applies station "
            "thresholds and orientation-aware stitching. Add more `--ckpts` "
            "entries (space-separated) to ensemble multiple trained members."
        ),
        code_cell(
            "# single member (after session 1):\n"
            "!python -m improvement.ensemble --ckpts runs/unetpp_spine_t4/best.pt \\\n"
            "    --thr station --stitch --out submission.csv\n"
            "\n"
            "# two-member ensemble (after session 2 — upload session-1 weights\n"
            "# as a Kaggle dataset or retrain, then uncomment):\n"
            "# !python -m improvement.ensemble \\\n"
            "#     --ckpts runs/unetpp_spine_t4/best.pt runs/unet_soft_ema/best.pt \\\n"
            "#     --thr station --stitch --out submission.csv"
        ),
        md_cell(
            "## 6. Package checkpoints for download\n"
            "\n"
            "Zip `runs/` so the trained weights (and the station-threshold JSON) "
            "can be saved as a Kaggle dataset / downloaded for local analysis."
        ),
        code_cell(
            "!zip -qr runs_improved.zip runs improvement/station_thresholds.json\n"
            "!ls -lh runs_improved.zip submission.csv"
        ),
    ]

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.10.12",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }

    OUT.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    print(f"wrote {OUT} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
