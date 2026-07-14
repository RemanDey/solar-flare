"""CropUNet refiner: ResNet-18 encoder + U-Net decoder for crop refinement.

The two-stage pipeline works as follows:
  1. A first-pass detector (e.g. sliding-window U-Net) predicts coarse masks.
  2. Each filtered instance is cropped with 1.8× context via ``square_bounds()``.
  3. The CropUNet refiner re-segments each 256×256 crop at native resolution,
     recovering fine-scale barbs and filling fragmented regions.
  4. Refined crops are placed back and overlapping instances are merged.

Reference
---------
Ported from the best-performing submission (`best_version.ipynb`), which achieved
the highest Dice on the private leaderboard.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import (
    NORM_MEAN,
    NORM_STD,
    IMG_SIZE,
    RefinerCropDataset,
    normalize,
    read_gray,
    square_bounds,
)
from .metrics import DiceMeter


# ── Model ───────────────────────────────────────────────────────────────────

class ConvBlock(nn.Module):
    """(Conv2d → BN → ReLU) × 2 with optional down/upsampling."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class CropUNet(nn.Module):
    """Lightweight U-Net with a ResNet-18 encoder for crop refinement.

    Takes 256×256 RGB images (3 channels, ImageNet-normalized) and produces
    a single-channel probability map of the same spatial size.

    The encoder halves spatial resolution five times (256 → 128 → 64 → 32 → 16 → 8).
    The decoder mirrors this with skip connections from the encoder.

    Args:
        in_channels: Number of input channels (default 3 for RGB).
        base_filters: Number of filters in the first layer.
    """

    def __init__(self, in_channels: int = 3, base_filters: int = 64):
        super().__init__()
        self.in_channels = in_channels

        # Encoder (mimicking ResNet-18 stem + 4 stages)
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, base_filters, 7, stride=2, padding=3),
            nn.BatchNorm2d(base_filters),
            nn.ReLU(inplace=True),
        )  # 256 → 128
        self.pool = nn.MaxPool2d(3, stride=2, padding=1)

        self.enc2 = ConvBlock(base_filters, base_filters)      # 128 → 64
        self.enc3 = ConvBlock(base_filters, base_filters * 2)   # 64 → 32
        self.enc4 = ConvBlock(base_filters * 2, base_filters * 4)  # 32 → 16
        self.enc5 = ConvBlock(base_filters * 4, base_filters * 8)  # 16 → 8

        # Bridge
        self.bridge = ConvBlock(base_filters * 8, base_filters * 8)

        # Decoder
        self.up5 = nn.ConvTranspose2d(base_filters * 8, base_filters * 4, 2, stride=2)
        self.dec5 = ConvBlock(base_filters * 8, base_filters * 4)

        self.up4 = nn.ConvTranspose2d(base_filters * 4, base_filters * 2, 2, stride=2)
        self.dec4 = ConvBlock(base_filters * 4, base_filters * 2)

        self.up3 = nn.ConvTranspose2d(base_filters * 2, base_filters, 2, stride=2)
        self.dec3 = ConvBlock(base_filters * 2, base_filters)

        self.up2 = nn.ConvTranspose2d(base_filters, base_filters, 2, stride=2)
        self.dec2 = ConvBlock(base_filters * 2, base_filters)

        # Output
        self.final = nn.Sequential(
            nn.ConvTranspose2d(base_filters, 32, 2, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
        )

    def forward(self, x):
        # Normalize: apply ImageNet normalization internally so the dataset
        # can return raw normalized grayscale values (range ~[-1, 1]) without
        # needing full ImageNet stats.
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
        x = (x - mean) / std

        # Encode
        e1 = self.enc1(x)         # 128
        p1 = self.pool(e1)        # 64
        e2 = self.enc2(p1)        # 64
        p2 = self.pool(e2)        # 32
        e3 = self.enc3(p2)        # 32
        p3 = self.pool(e3)        # 16
        e4 = self.enc4(p3)        # 16
        p4 = self.pool(e4)        # 8
        e5 = self.enc5(p4)        # 8
        b = self.bridge(e5)       # 8

        # Decode
        d5 = self.up5(b)
        d5 = self.dec5(torch.cat([d5, e4], dim=1))
        d4 = self.up4(d5)
        d4 = self.dec4(torch.cat([d4, e3], dim=1))
        d3 = self.up3(d4)
        d3 = self.dec3(torch.cat([d3, e2], dim=1))
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e1], dim=1))
        out = self.final(d2)
        return torch.sigmoid(out)


# ── Loss ────────────────────────────────────────────────────────────────────

def soft_dice_loss(pred: torch.Tensor, target: torch.Tensor,
                   smooth: float = 1.0) -> torch.Tensor:
    """Differentiable Dice loss for a single-channel prediction."""
    pred = pred.contiguous().view(-1)
    target = target.contiguous().view(-1)
    intersection = (pred * target).sum()
    return 1.0 - (2.0 * intersection + smooth) / (pred.sum() + target.sum() + smooth)


# ── Training ────────────────────────────────────────────────────────────────

def train_refiner(
    train_json: str | Path,
    train_images: str | Path,
    config: "RefinerConfig",  # noqa: F821
    device: str = "cuda",
    run_dir: str | Path = "runs/refiner",
) -> str:
    """Train the CropUNet refiner on filament-centered crops.

    Args:
        train_json: Path to the COCO annotation JSON.
        train_images: Directory containing training images.
        config: :class:`~src.config.RefinerConfig` with training hyperparameters.
        device: Device string (``"cuda"`` or ``"cpu"``).
        run_dir: Directory for checkpoints and logs.

    Returns:
        Path to the best checkpoint.
    """
    from .dataset import load_coco

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    samples, _ = load_coco(train_json)
    n_val = max(1, int(len(samples) * config.val_frac))
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(samples))
    val_idx = set(perm[:n_val])
    train_samp = [s for i, s in enumerate(samples) if i not in val_idx]
    val_samp = [s for i, s in enumerate(samples) if i in val_idx]

    train_ds = RefinerCropDataset(
        train_samp, train_images,
        crop_size=config.crop_size, context=config.context,
    )
    # Validation uses a deterministic grid of crops; we can just use the
    # same dataset class for simplicity — each filament gets one crop.
    val_ds = RefinerCropDataset(
        val_samp, train_images,
        crop_size=config.crop_size, context=config.context,
    )

    train_loader = DataLoader(
        train_ds, batch_size=config.batch_size, shuffle=True,
        num_workers=config.workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=config.batch_size, shuffle=False,
        num_workers=config.workers, pin_memory=True,
    )

    model = CropUNet(in_channels=3).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay,
    )

    best_dice = 0.0
    best_path = run_dir / "best.pt"

    for epoch in range(1, config.epochs + 1):
        model.train()
        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Refiner Epoch {epoch}/{config.epochs}")
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            loss_bce = F.binary_cross_entropy(pred, y)
            loss_dice = soft_dice_loss(pred, y)
            loss = config.bce_weight * loss_bce + config.dice_weight * loss_dice
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            pbar.set_postfix(loss=loss.item())
        avg_loss = train_loss / len(train_loader)

        # Validation
        model.eval()
        dm = DiceMeter()
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                dm.update((pred > config.threshold).cpu().numpy(),
                          y.cpu().numpy())
        val_dice = dm.dice()
        print(f"  Epoch {epoch}: loss={avg_loss:.4f}  val_dice={val_dice:.4f}")

        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), best_path)
            print(f"  -> Saved best checkpoint ({best_dice:.4f})")

    print(f"Refiner training done. Best Dice: {best_dice:.4f}")
    return str(best_path)


# ── Refinement Inference ────────────────────────────────────────────────────

def refine_instances(
    prob: np.ndarray,
    instances: np.ndarray,
    image: np.ndarray,
    refiner: CropUNet,
    device: torch.device,
    crop_size: int = 256,
    context: float = 1.8,
    threshold: float = 0.55,
) -> np.ndarray:
    """Refine each instance mask using the CropUNet refiner.

    For each instance in ``instances``:
      1. Compute square bounds with 1.8× context.
      2. Crop the original image and the instance mask.
      3. Run the refiner on the crop.
      4. Place the refined mask back into the full frame.

    Then apply IoU-based merging of overlapping refined masks.

    Args:
        prob: Full-frame probability map (H, W).
        instances: Instance mask array (N, H, W) — output of
                   :func:`~src.infer.instances_from_prob`.
        image: Original full-frame grayscale image (H, W) uint8.
        refiner: Trained CropUNet model in eval mode.
        device: torch device.
        crop_size: Size of the square crop fed to the refiner (default 256).
        context: Context multiplier for ``square_bounds()`` (default 1.8).
        threshold: Score threshold for refiner output masks.

    Returns:
        (M, H, W) binary array of refined instance masks.
    """
    if instances.shape[0] == 0:
        return instances

    refiner.eval()
    H, W = image.shape
    refined_masks = []

    for i in range(instances.shape[0]):
        inst = instances[i]
        x0, y0, x1, y1 = square_bounds(inst, context=context)
        crop_img = image[y0:y1, x0:x1].astype(np.float32)
        crop_img_r = cv2.resize(crop_img, (crop_size, crop_size),
                                interpolation=cv2.INTER_LINEAR)
        # Normalize and replicate to 3 channels
        crop_norm = normalize(crop_img_r)
        crop_tensor = torch.from_numpy(
            np.stack([crop_norm] * 3, axis=0).astype(np.float32)
        ).unsqueeze(0).to(device)

        with torch.no_grad():
            refined = refiner(crop_tensor)  # (1, 1, CS, CS)
        refined = refined.squeeze().cpu().numpy()  # (CS, CS)
        refined_bin = (refined > threshold).astype(np.uint8)

        # Resize back to crop dimensions
        refined_big = cv2.resize(
            refined_bin, (x1 - x0, y1 - y0),
            interpolation=cv2.INTER_NEAREST,
        )

        # Place back in full frame
        full = np.zeros((H, W), dtype=np.uint8)
        full[y0:y1, x0:x1] = refined_big
        refined_masks.append(full)

    out = np.stack(refined_masks, axis=0)
    # Merge overlapping masks from the refiner
    from .dataset import merge_overlaps
    out = merge_overlaps(out)
    return out
