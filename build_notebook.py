import json
import os
import glob
import base64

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

# 1. Title and dependencies
cells.append(create_cell('markdown', '# Solar Flare Filament Segmentation - Kaggle Training Pipeline\n\nThis notebook unpacks the necessary code and runs the training and inference pipeline.'))

# Kaggle preinstalls torch/torchvision/opencv/pandas/scipy/Pillow/pyyaml.
# Do NOT reinstall torch (breaks the GPU build) and do NOT install pydensecrf
# (no wheel, the build failure aborts the whole pip command). pydensecrf is
# only needed for the optional `refine: crf` mode, which is off by default.
install_cmd = """!pip install -q pycocotools segmentation-models-pytorch torchmetrics"""
cells.append(create_cell('code', install_cmd))

# Set up directory structure
cells.append(create_cell('code', "import os\nos.makedirs('src', exist_ok=True)\nos.makedirs('configs', exist_ok=True)"))

# 2. Write src files
src_files = glob.glob('src/*.py')
for filepath in src_files:
    content = get_file_content(filepath)
    
    if filepath == 'src/config.py':
        import re
        data_root_snippet = (
            "_DATA_CANDIDATES = [\n"
            "    Path('/kaggle/input/competitions/filament-segmentation-2026/MAGFiLO_1.0_Kaggle_2026'),\n"
            "    Path('/kaggle/input/filament-segmentation-2026/MAGFiLO_1.0_Kaggle_2026'),\n"
            "    Path('MAGFiLO_1.0_Kaggle_2026'),\n"
            "]\n"
            "DATA_ROOT = next((p for p in _DATA_CANDIDATES if p.exists()), _DATA_CANDIDATES[0])"
        )
        content = re.sub(r"DATA_ROOT = .*", data_root_snippet.replace("\\", r"\\"), content)
        content = re.sub(r"TRAIN_JSON = .*", r"TRAIN_JSON = DATA_ROOT / 'train' / 'MAGFiLO_1.0_Annotations_kaggle2026_train.json'", content)

    # prepend with %%writefile
    cell_code = f"%%writefile {filepath}\n" + content
    cells.append(create_cell('code', cell_code))

# 3. Write configs
config_files = glob.glob('configs/*.yaml')
for filepath in config_files:
    content = get_file_content(filepath)
    cell_code = f"%%writefile {filepath}\n" + content
    cells.append(create_cell('code', cell_code))


# 5. Training command
cells.append(create_cell('markdown', '## Train Model\nTrain SCSSNet (or change config below)'))
train_cmd = """!python -m src.train --config configs/scssnet_resnet34.yaml --epochs 15 --workers 2"""
cells.append(create_cell('code', train_cmd))

# 6. Inference command
cells.append(create_cell('markdown', '## Inference & Submission'))
infer_cmd = """!python -m src.infer --ckpt runs/scssnet_r34/best.pt --out submission.csv"""
cells.append(create_cell('code', infer_cmd))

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

with open('kaggle_training.ipynb', 'w') as f:
    json.dump(notebook, f, indent=1)

print("Created kaggle_training.ipynb successfully!")
