"""Training script for the filament segmentation U-Net.

Usage:
    python -m src.train --epochs 20 --crop 512 --batch-size 6

Checkpoints (best validation Dice) are written to runs/<name>/best.pt.
"""

import argparse
import json
import time
from pathlib import Path

import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader

from .dataset import FilamentCropDataset, FilamentValDataset, load_coco, split_by_file
from .model import build_model, get_device

DATA_ROOT = Path("MAGFiLO_1.0_Kaggle_2026")
TRAIN_JSON = DATA_ROOT / "train" / "MAGFiLO_1.0_Annotations_kaggle2026_train.json"
TRAIN_IMAGES = DATA_ROOT / "train" / "train_images"


def dice_from_logits(logits, target, thr=0.5, eps=1.0):
    """Soft-thresholded batch Dice for monitoring."""
    pred = (torch.sigmoid(logits) > thr).float()
    inter = (pred * target).sum()
    return ((2 * inter + eps) / (pred.sum() + target.sum() + eps)).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="unet_r34")
    ap.add_argument("--arch", default="unet")
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--steps-per-epoch", type=int, default=350)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", default=None, help="checkpoint to resume weights from")
    args = ap.parse_args()

    device = get_device()
    print(f"device: {device}")

    samples, file_names = load_coco(TRAIN_JSON)
    train_samples, val_samples, val_files = split_by_file(samples, file_names, args.val_frac)
    print(f"samples: {len(train_samples)} train / {len(val_samples)} val "
          f"({len(val_files)} held-out observations)")

    train_ds = FilamentCropDataset(
        train_samples, TRAIN_IMAGES, crop=args.crop,
        length=args.steps_per_epoch * args.batch_size,
    )
    val_ds = FilamentValDataset(val_samples, TRAIN_IMAGES, crop=args.crop)
    print(f"val tiles: {len(val_ds)}")

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, num_workers=args.workers,
                          persistent_workers=args.workers > 0, pin_memory=False)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, num_workers=args.workers,
                        persistent_workers=args.workers > 0)

    model = build_model(args.arch, args.encoder).to(device)
    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location="cpu")["model"])
        print(f"resumed weights from {args.resume}")

    dice_loss = smp.losses.DiceLoss(mode="binary")
    bce_loss = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(3.0, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    out_dir = Path("runs") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    history, best_dice = [], 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, tr_loss, n = time.time(), 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = dice_loss(logits, y) + 0.5 * bce_loss(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tr_loss += loss.item()
            n += 1
        sched.step()

        model.eval()
        va_loss, va_dice, m = 0.0, 0.0, 0
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                va_loss += (dice_loss(logits, y) + 0.5 * bce_loss(logits, y)).item()
                va_dice += dice_from_logits(logits, y)
                m += 1
        va_loss, va_dice = va_loss / m, va_dice / m
        dt = time.time() - t0
        print(f"epoch {epoch:3d}/{args.epochs}  train_loss {tr_loss/n:.4f}  "
              f"val_loss {va_loss:.4f}  val_dice {va_dice:.4f}  {dt:.0f}s", flush=True)
        history.append({"epoch": epoch, "train_loss": tr_loss / n,
                        "val_loss": va_loss, "val_dice": va_dice, "sec": dt})
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))

        torch.save({"model": model.state_dict(), "epoch": epoch,
                    "val_dice": va_dice, "args": vars(args)}, out_dir / "last.pt")
        if va_dice > best_dice:
            best_dice = va_dice
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "val_dice": va_dice, "args": vars(args)}, out_dir / "best.pt")

    print(f"done. best val dice {best_dice:.4f} -> {out_dir/'best.pt'}")


if __name__ == "__main__":
    main()
