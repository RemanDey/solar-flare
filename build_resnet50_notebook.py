import json
import os
import glob
import re

def get_file_content(path):
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()

def create_cell(source_type, content):
    if source_type == 'markdown':
        return {
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + '\n' for line in content.split('\n')]
        }
    else:
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + '\n' for line in content.split('\n')]
        }

cells = []

# 1. Title and intro
cells.append(create_cell('markdown', '''# Solar Filament Segmentation — ResNet-50 Kaggle Training Pipeline

This notebook trains **all 6 architectures** with **ResNet-50** backbone on the MAGFiLO dataset.

| Config | Arch | Encoder | Run Name |
|--------|------|---------|----------|
| `configs/unet_resnet50.yaml` | U-Net | ResNet-50 | `unet_r50` |
| `configs/unetpp_resnet50.yaml` | U-Net++ | ResNet-50 | `unetpp_r50` |
| `configs/deeplabv3plus_resnet50.yaml` | DeepLabV3+ | ResNet-50 | `dl3p_r50` |
| `configs/fpn_resnet50.yaml` | FPN | ResNet-50 | `fpn_r50` |
| `configs/pan_resnet50.yaml` | PAN | ResNet-50 | `pan_r50` |
| `configs/scssnet_resnet50.yaml` | SCSSNet | ResNet-50 | `scssnet_r50` |

**GPU memory note:** ResNet-50 has 4× the bottleneck channels of ResNet-34.
Batch sizes are reduced accordingly. If you hit OOM, lower `accum_steps` further.
'''))

# 2. Install dependencies
cells.append(create_cell('code', '''!pip install torch torchvision opencv-python-headless pycocotools segmentation-models-pytorch torchmetrics pandas scipy Pillow pyyaml pydensecrf'''))

# 3. Create directories
cells.append(create_cell('code', "import os\nos.makedirs('src', exist_ok=True)\nos.makedirs('configs', exist_ok=True)"))

# 4. Write src files (same as main repo)
src_files = sorted(glob.glob('src/*.py'))
for filepath in src_files:
    content = get_file_content(filepath)
    fname = os.path.basename(filepath)

    # Patch DATA_ROOT for Kaggle input path
    if fname == 'config.py':
        content = re.sub(
            r"DATA_ROOT = .*",
            r"DATA_ROOT = Path('/kaggle/input/filament-segmentation-2026/MAGFiLO_1.0_Kaggle_2026')",
            content
        )
        content = re.sub(
            r"TRAIN_JSON = .*",
            r"TRAIN_JSON = DATA_ROOT / 'train' / 'MAGFiLO_1.0_Annotations_kaggle2026_train.json'",
            content
        )

    cell_code = f"%%writefile {filepath}\n" + content
    cells.append(create_cell('code', cell_code))

# 5. Write ResNet-50 config files only
resnet50_configs = sorted(glob.glob('configs/*resnet50.yaml'))
for filepath in resnet50_configs:
    content = get_file_content(filepath)
    cell_code = f"%%writefile {filepath}\n" + content
    cells.append(create_cell('code', cell_code))

# 6. Build and install the package
cells.append(create_cell('markdown', '''## Verify Setup

Check that the dataset is in place and the module can be imported.
'''))

cells.append(create_cell('code', '''import sys
sys.path.insert(0, '.')
from src.config import Config, TRAIN_JSON, TRAIN_IMAGES, TEST_IMAGES
from src.model import build_model, get_device
from src.dataset import load_coco
import torch

samples, files = load_coco(TRAIN_JSON)
print(f"Dataset: {len(files)} unique observations, {len(samples)} annotated samples")
print(f"Train images: {TRAIN_IMAGES}")
print(f"Test images:  {TEST_IMAGES}")
print(f"Device:       {get_device()}")

# Quick model build test
cfg = Config()
cfg.model.encoder = "resnet50"
m = build_model(cfg.model)
n_params = sum(p.numel() for p in m.parameters())
print(f"U-Net + ResNet-50: {n_params:,} params")
'''))

# 7. Training loop over all 6 configs
cells.append(create_cell('markdown', '''## Train All ResNet-50 Models

Each model trains for the configured number of epochs with checkpointing.
Adjust `--epochs` below to reduce training time on Kaggle (e.g. `--epochs 20`).

The training loop runs each config **sequentially**.
If you want to train only one model, uncomment the single line at the end.
'''))

train_loop = '''
# List of configs to train
CONFIGS = [
    "configs/unet_resnet50.yaml",
    "configs/unetpp_resnet50.yaml",
    "configs/deeplabv3plus_resnet50.yaml",
    "configs/fpn_resnet50.yaml",
    "configs/pan_resnet50.yaml",
    "configs/scssnet_resnet50.yaml",
]

EPOCHS = None  # set to e.g. 30 to override the config's epochs, or None to use config default

for cfg_path in CONFIGS:
    name = cfg_path.replace("configs/", "").replace(".yaml", "")
    print(f"\\n{'='*60}")
    print(f"Training {name} ...")
    print(f"{'='*60}")
    extra = f" --epochs {EPOCHS}" if EPOCHS else ""
    # Stage 1 only — full-frame fine-tuning disabled by default.
    # Set --full-frame-epochs 5 to enable Stage 2.
    !python -m src.train --config {cfg_path}{extra}
'''
cells.append(create_cell('code', train_loop))

# 8. Optional: train single model
cells.append(create_cell('markdown', '''### Train a Single Model

Uncomment one of the lines below to train only one architecture.
'''))

cells.append(create_cell('code', '''# !python -m src.train --config configs/unet_resnet50.yaml --epochs 80
# !python -m src.train --config configs/unetpp_resnet50.yaml --epochs 80
# !python -m src.train --config configs/deeplabv3plus_resnet50.yaml --epochs 80
# !python -m src.train --config configs/fpn_resnet50.yaml --epochs 80
# !python -m src.train --config configs/pan_resnet50.yaml --epochs 80
# !python -m src.train --config configs/scssnet_resnet50.yaml --epochs 80
'''))

# 9. Inference for all models
cells.append(create_cell('markdown', '''## Inference & Submission

Run inference for each trained model to produce separate submission CSVs.
'''))

cells.append(create_cell('code', '''
import os
from pathlib import Path

# All 6 run directories and their output CSVs
RUNS = [
    ("runs/unet_r50",     "submission_unet_r50.csv"),
    ("runs/unetpp_r50",   "submission_unetpp_r50.csv"),
    ("runs/dl3p_r50",     "submission_dl3p_r50.csv"),
    ("runs/fpn_r50",      "submission_fpn_r50.csv"),
    ("runs/pan_r50",      "submission_pan_r50.csv"),
    ("runs/scssnet_r50",  "submission_scssnet_r50.csv"),
]

for run_dir, out_csv in RUNS:
    best_pt = Path(run_dir) / "best.pt"
    if not best_pt.exists():
        print(f"SKIP {run_dir} — no checkpoint found")
        continue
    print(f"Inferring {run_dir} -> {out_csv}")
    !python -m src.infer --ckpt {best_pt} --out {out_csv}
'''))

# 10. Evaluate all models
cells.append(create_cell('markdown', '''## Validation Metrics

Evaluate each trained model on the held-out validation set.
'''))

cells.append(create_cell('code', '''
for run_dir, _ in RUNS:
    best_pt = Path(run_dir) / "best.pt"
    if not best_pt.exists():
        continue
    print(f"\\n{'='*50}")
    print(f"Evaluating {run_dir}")
    print(f"{'='*50}")
    !python -m src.evaluate --ckpt {best_pt} --limit 10
'''))

# 11. Ensemble all 6 models
cells.append(create_cell('markdown', '''## Ensemble All ResNet-50 Models

Average probabilities from all 6 models for a final submission.
'''))

cells.append(create_cell('code', '''
# Build a comma-separated list of available checkpoints
ckpts = ",".join(f"{run_dir}/best.pt" for run_dir, _ in RUNS if Path(f"{run_dir}/best.pt").exists())
if ckpts:
    print(f"Ensembling: {ckpts}")
    !python -m src.infer --ckpt {ckpts} --out submission_ensemble_r50.csv
else:
    print("No checkpoints found for ensembling")
'''))

# Build notebook JSON
notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {
                "name": "ipython",
                "version": 3
            },
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.8.10"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

out_path = 'kaggle_resnet50.ipynb'
with open(out_path, 'w') as f:
    json.dump(notebook, f, indent=1)

print(f"Created {out_path} successfully!")
print(f"  - {len(src_files)} source files embedded")
print(f"  - {len(resnet50_configs)} ResNet-50 configs embedded")
print(f"  - {len(cells)} cells total")
