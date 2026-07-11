# Solar Filament Segmentation Challenge 2026

Automatic Segmentation of Solar Filaments using Computer Vision algorithms (with or without fitting) from GONG's H-Alpha Observations

## Overview

### TASK

Participants are invited to develop algorithms for the automated segmentation of solar filaments. Any computational approach may be employed, including traditional image-processing techniques, machine learning methods, and state-of-the-art deep neural network architectures. The objective of this challenge is to develop an algorithm---whether novel or existing---that generates accurate segmentation masks for individual solar filaments. For each filament, the predicted mask should capture the complete extent of the filament, including its fine-scale structures, while minimizing the inclusion of non-filament regions. The challenge emphasizes robust and precise delineation of filament morphology across a diverse set of solar observations.

### GOAL

This competition focuses on the pixel-level precision of filament segmentation masks. The primary evaluation criterion is the **Dice score**, which quantifies the degree of overlap between the predicted and ground-truth segmentation masks (see `torchmetrics.segmentation.DiceScore`). In addition to segmentation accuracy, the evaluation framework incorporates penalties related to fragmentation and over-segmentation (e.g., one-to-many and many-to-one correspondences between predicted and ground-truth filament structures), as well as the end-to-end computational efficiency of the proposed method.

# Description

## What Are Solar Filaments?

Filaments (as shown below) are dense "clouds" of solar material suspended by magnetic field lines above photospheric neutral lines. The significance of filaments for space weather research lies in the fact that they are at the core of solar eruptions, including Coronal Mass Ejections (CMEs), solar flares, and Solar Energetic Particle (SEP) storms. An Earth-directed CME can cause enormous damage to the electric power grid, disrupt GPS systems, create radiation hazards for passengers and crew on polar flights, and be lethal to astronauts traveling outside the protective bubble provided by the Earth's magnetosphere. This is why solar filaments are a critical event type in space weather research and forecasting operations.

---

## What Is MAGFiLO?

MAGFiLO, short for **Manually Annotated GONG Filaments from H-Alpha Observations**, is the ground-truth dataset of filament segmentation masks (DOI: **10.1038/s41597-024-03876-y**). It was created for the training and evaluation of machine-learning algorithms, as well as traditional computer-vision algorithms.

The illustration below shows an H-Alpha observation of the Sun, in which solar filaments have been identified by expert human annotators. Although the dataset includes additional annotations, such as bounding boxes, filament spines, and class labels, this competition focuses exclusively on the segmentation masks of solar filaments.

MAGFiLO is the testbed for all participants' models.

See the **Data** tab for more details.

---

## What Are the Main Challenges?

Although recent advances in object segmentation have led to remarkable performance across many domains, solar filament segmentation remains a challenging task for several reasons:

* **Fine-scale structures.** Accurately capturing fine filament structures, such as barbs, remains difficult. Barbs are thin, thread-like features that extend from the main body of a filament along a characteristic orientation. Their orientation relative to the filament spine carries important information about the filament's underlying magnetic field configuration.

* **Background noise and image quality.** Distinguishing filament material (dark regions) from background structures and noise is nontrivial. Since the observations used in this competition originate from ground-based observatories, they are affected by various sources of noise and imaging artifacts. Accurately identifying small-scale filament structures while suppressing background noise remains a significant challenge.

* **Structural continuity.** Existing segmentation algorithms often struggle to identify solar filaments as contiguous physical structures. Instead, they may produce fragmented segmentations or segment clusters of nearby dark regions ("islands"), resulting in incomplete or physically inconsistent representations of the filament morphology.

---

# Evaluation

All submissions are judged based on the following rubric:

### Quantitative Comparison (70%)

* Mean Dice score (using `torchmetrics.segmentation.DiceScore`)
* Distribution of Dice scores
* Distribution of IoU scores
* Distribution of one-to-many and many-to-one relations between the ground-truth and predicted segmentations

### Qualitative Comparison (30%)

* Detailed description of the entire pipeline (from preprocessing to final prediction, including the architecture of the utilized algorithm)
* The apparent morphology of predicted segmentations on H-Alpha images
* The quality of code (modularity and documentation)

**Note:** Evaluation of the above criteria is contingent upon the availability of the source code. Please refer to the Open-Access Policy section for details.

---

# Submission File

Participants must upload **one CSV file** for the entire test set, where each row corresponds to one predicted filament.

Example:

| filament_id        | segmentation_rle |
| ------------------ | ---------------- |
| 20150125172714Mh_1 | f8uSDds...       |
| 20150125172714Mh_2 | KHT%$HD...       |
| 20150125172714Mh_3 | YQNEgn1...       |
| 20170501024112Bh_1 | HBy4d6D...       |

### CSV Requirements

* **`filament_id`**

  * Contains a unique ID for each predicted filament.
  * Example: `20150125172714Mh_2`.

* **`segmentation_rle`**

  * Contains the segmentation mask encoded as **COCO Run-Length Encoding (RLE) counts**.
  * Example:

    ```
    Vj@2j016150201`PNA]o1c@N19G1N1103L0104JYamT3
    ```
  * **Do not include quotation marks**.

### Notes

* Only store the **RLE counts**.
* **Do not store the image size.**
* All images have a fixed size of **2048 × 2048 pixels**.

To convert predicted masks into the required format, use the **`pycocotools`** package, specifically:

* `annToMask`
* `decodeMask`
* `encodeMask`

(See `coco.py` for implementation details.)

### Filament ID Rules

The suffix (`_1`, `_2`, `_3`, ...) is **only used to make IDs unique**.

For example, if your algorithm detects three filaments in image `20150125172714Mh`, your CSV should contain:

```
20150125172714Mh_1
20150125172714Mh_2
20150125172714Mh_3
```

The numbering itself does **not** need to match the ground truth. During evaluation, predicted filaments are matched to ground-truth filaments based on **mask overlap**, not on the index.

### Leaderboard

* The public leaderboard reports the **mean Dice score** on approximately **50%** of the test images.
* The remaining images are used for the private leaderboard, visible only to the competition organizers until final evaluation.
* For a robust solution, public and private leaderboard scores should be similar.

# Citation

Azim Ahmadzadeh, Dustin J. Kempton, Qin Li, and Alexei A. Pevtsov. Solar Filament Segmentation Challenge 2026. https://kaggle.com/competitions/filament-segmentation-2026, 2026. Kaggle.



# Dataset Description

This competition provides two essential components:

1. **H-Alpha solar images**
2. **Ground-truth filament annotations**

Download the complete dataset by selecting **Download All → Download as ZIP**. After extracting the archive, the directory structure is:

```text
MAGFiLO_1.0_Kaggle_2026/
├── train/
│   ├── train_images/
│   └── MAGFiLO_1.0_Annotations_kaggle2026_train.json
└── test/
    └── test_images/
```

---

# Images and Annotations

The objective of this competition is to identify and segment **solar filaments** from **H-Alpha observations** collected by the **Global Oscillations Network Group (GONG)**.

The dataset uses the same observations that were manually annotated to create the **MAGFiLO** benchmark.

## Image Properties

| Property | Value |
|----------|-------|
| Image Type | Grayscale |
| Resolution | **2048 × 2048** pixels |
| Original Format | FITS |
| Competition Format | 8-bit JPEG |

> **Important:** Although the files are stored as JPEG images, they are **grayscale**. They should **not** be processed as RGB images.

---

# Image Naming Convention

Each image filename encodes its capture timestamp and the observing instrument.

```text
YYYYMMDDHHMMSSII.jpeg
```

Example:

```text
20260901165702Bh.jpeg
```

This corresponds to:

- **Date:** September 1, 2026
- **Time:** 16:57:02
- **Observatory:** Big Bear Solar Observatory (`Bh`)

---

# Multiple Annotations per Image

A single H-Alpha image may contain **multiple solar filaments**.

Additionally, the same image may have been independently annotated by multiple human experts.

Example:

```text
20260901165702Bh.jpeg

010101-20260901165702Bh
010102-20260901165702Bh
```

Although these refer to the **same underlying image**, they should be treated as **independent annotated samples**.

---

# Ground Truth Format

The ground-truth annotations consist of **filament segmentation masks**.

For storage efficiency, the masks are stored using **Run-Length Encoding (RLE)** instead of binary masks.

The conversion between:

- Binary Mask → RLE
- RLE → Binary Mask

is **lossless**.

---

# COCO Dataset Format

Annotations follow the standard **COCO** dataset specification.

```json
{
    "info": info,
    "images": [image],
    "annotations": [annotation],
    "licenses": [license],
    "categories": [category]
}
```

This allows direct use of the **pycocotools** package.

---

# JSON Schema

## info

Dataset metadata.

```json
info {
    "year": int,
    "version": str,
    "description": str,
    "contributor": str,
    "url": str,
    "date_created": datetime
}
```

---

## licenses

Information about image licensing.

```json
license {
    "id": int,
    "name": str,
    "url": str
}
```

---

## categories

Filament class definitions.

```json
categories [
    {
        "id": int,
        "name": str,
        "supercategory": str
    }
]
```

---

## images

Metadata describing each annotated image.

```json
image {
    "id": str,
    "width": int,
    "height": int,
    "file_name": str,
    "license": int,
    "date_captured": datetime
}
```

---

## annotations

Information describing one filament.

```json
annotation {
    "id": str,
    "image_id": int,
    "category_id": int,
    "segmentation": [[]],
    "area": float,
    "spine": [],
    "bbox": [x, y, width, height],
    "iscrowd": 0
}
```

---

# Dataset Components

| Field | Description |
|--------|-------------|
| **info** | Dataset metadata |
| **images** | Information about every annotated image |
| **annotations** | Segmentation and metadata for each filament |
| **licenses** | Image licensing information |
| **categories** | Filament class definitions |

---

# Annotation Details

## Bounding Box

```text
[x, y, width, height]
```

where

- **x** = left coordinate
- **y** = top coordinate

All coordinates are measured in **pixels**.

---

## Segmentation

Each segmentation is represented by a single polygon.

```text
[
x₀, y₀,
x₁, y₁,
...
xₙ₋₁, yₙ₋₁
]
```

The polygon is closed, meaning

```text
x₀ = xₙ₋₁
y₀ = yₙ₋₁
```

Although stored as a list, **each annotation contains only one polygon**.

---

## Area

`annotation["area"]`

Represents the area of the **segmentation mask**, **not** the bounding box.

It is computed using **pycocotools** after converting the polygon into RLE.

---

## Spine

The filament spine is stored as a connected polyline.

```text
[
x₀, y₀,
x₁, y₁,
...
xₙ₋₁, yₙ₋₁
]
```

Characteristics:

- Continuous path
- No disconnected segments
- Represents the filament's central axis

---

## Crowd Flag

```text
annotation["iscrowd"] = 0
```

Every annotation corresponds to **one individual filament**.

No grouped filament annotations are present.

---

# Filament Classes

| ID | Class |
|----|-------|
| 1 | Left |
| 2 | Right |
| 3 | Unidentifiable |
| 4 | Ambiguous |

---

# Image IDs

Each image ID combines:

- Annotator batch
- Original image filename

Example:

```text
010401-20160920230134Lh
```

This indicates:

- Annotator Batch: **010401**
- Image: **20160920230134Lh.jpg**

The same image may also appear with IDs such as:

```text
010402-20160920230134Lh
010403-20160920230134Lh
```

representing annotations from different experts.

---

# Annotation IDs

Each filament annotation is assigned a globally unique identifier.

Example:

```text
a7639f8a-c76d-43a7-b392-e75842262b75
```

These IDs are automatically generated by the annotation platform and uniquely identify each filament annotation.

---

# Using pycocotools

Since the dataset follows the COCO standard, common operations such as loading annotations, decoding masks, encoding masks, computing areas, and evaluating predictions can be performed directly using the **pycocotools** library.

This significantly simplifies preprocessing, visualization, and model evaluation workflows.


# Organiser's Remarks


Dear Contestants, We encourage all participants to focus primarily on developing high-quality, scientifically meaningful segmentation methods rather than optimizing exclusively for the leaderboard. The leaderboard score is only one component of the overall evaluation (may be misleading) and should not be interpreted as a definitive measure of a submission's final standing. Because the final evaluation incorporates additional criteria, the leaderboard rankings may differ from the final competition results. The evaluation rubric is provided on the Evaluation Criteria section.)

As the submission deadline approaches, the organizing committee will contact participants with detailed instructions for the required materials (i.e., predictions, code, and report) to be used for final evaluation and scoring of the team. Please ensure that your code and documentation are prepared for review in accordance with the competition rules.

Thanks for showing interest in this competition!


# For dataset download:-

#!/bin/bash
kaggle competitions download -c filament-segmentation-2026