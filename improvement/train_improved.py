"""Improved training entry point (Improvements B, D, F, I).

Extends the Stage-1 crop training from ``src.train`` with:

* ``--ema-decay``      (F) exponential moving average of weights; the EMA
                       model is validated/checkpointed instead of the raw one.
* ``--spine``          (B) spine-polyline auxiliary head: the model predicts
                       2 channels (filament + spine); the aux Dice loss is
                       weighted by ``--spine-weight``.
* ``--soft-labels``    (D) multi-annotator consensus soft targets (one sample
                       per underlying JPEG instead of per annotator pass).
* ``--preprocess``     (I) limb-darkening flattening / disk CLAHE applied to
                       every image at load time (use the same mode at
                       inference: ``improvement.ensemble --preprocess ...``).

``--spine`` and ``--soft-labels`` are mutually exclusive (rasterized spines
are per-annotator, consensus masks are per-image).

Checkpoints keep the ``{"model", "epoch", "val_dice", "config"}`` layout of
``src.train``, so they load directly in ``src.infer`` / ``src.evaluate`` /
``improvement.ensemble`` (spine checkpoints must be run through
``improvement.ensemble``, which slices the filament channel).

How to run
----------
::

    # recommended first run: 80 epochs, EMA, spine head, Tversky config
    python -m improvement.train_improved --config configs/unetpp.yaml \\
        --name unetpp_spine_ema --epochs 80 --ema-decay 0.999 \\
        --spine --spine-weight 0.3

    # soft-label variant
    python -m improvement.train_improved --config configs/unet_resnet34.yaml \\
        --name unet_soft --epochs 80 --ema-decay 0.999 --soft-labels

    # inspect the resolved plan without training
    python -m improvement.train_improved ... --dry-run
"""

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.config import Config, TRAIN_IMAGES, TRAIN_JSON
from src.dataset import (
    FilamentCropDataset,
    FilamentValDataset,
    build_augment,
    load_coco,
    split_by_file,
)
from src.model import build_model, get_device
from src.train import build_loss, dice_from_logits

from .ema import ModelEMA
from .preprocess import PREPROCESS_MODES, build_preprocess
from .soft_labels import SoftLabelCropDataset, group_by_file
from .spine import SpineAuxCropDataset, SpineAuxLoss, SpineAuxValDataset


def filament_dice(logits, target, thr=0.5):
    """Monitoring Dice on the filament channel only (works for 1- or 2-ch)."""
    return dice_from_logits(logits[:, :1], target[:, :1], thr=thr)


def build_datasets(cfg, args, train_samples, val_samples, augment_fn, preprocess_fn):
    """Assemble train/val datasets for the selected label mode."""
    length = cfg.steps_per_epoch * cfg.batch_size
    common = dict(crop=cfg.crop_size, pos_bias=cfg.pos_bias, augment_fn=augment_fn)
    if args.spine:
        train_ds = SpineAuxCropDataset(
            train_samples, TRAIN_IMAGES, length=length,
            spine_thickness=args.spine_thickness, preprocess_fn=preprocess_fn,
            **common)
        val_ds = SpineAuxValDataset(
            val_samples, TRAIN_IMAGES, crop=cfg.crop_size,
            spine_thickness=args.spine_thickness, preprocess_fn=preprocess_fn)
    elif args.soft_labels:
        groups = group_by_file(train_samples)
        print(f"soft labels: {len(train_samples)} annotator passes -> "
              f"{len(groups)} consensus images")
        train_ds = SoftLabelCropDataset(
            groups, TRAIN_IMAGES, length=length,
            preprocess_fn=preprocess_fn, **common)
        # Validation stays per-annotator so Dice is comparable across runs.
        val_ds = FilamentValDataset(val_samples, TRAIN_IMAGES, crop=cfg.crop_size)
    else:
        train_ds = FilamentCropDataset(
            train_samples, TRAIN_IMAGES, length=length, **common)
        val_ds = FilamentValDataset(val_samples, TRAIN_IMAGES, crop=cfg.crop_size)
    return train_ds, val_ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="YAML config to load")
    ap.add_argument("--name", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--crop-size", dest="crop_size", type=int, default=None)
    ap.add_argument("--steps-per-epoch", dest="steps_per_epoch", type=int, default=None)
    ap.add_argument("--warmup-epochs", dest="warmup_epochs", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--resume", default=None, help="checkpoint to resume weights from")
    # Improvements
    ap.add_argument("--ema-decay", type=float, default=0.999,
                    help="EMA decay per step (0 disables EMA)")
    ap.add_argument("--spine", action="store_true",
                    help="add spine auxiliary output channel (Improvement B)")
    ap.add_argument("--spine-weight", type=float, default=0.3)
    ap.add_argument("--spine-thickness", type=int, default=5)
    ap.add_argument("--soft-labels", action="store_true",
                    help="multi-annotator consensus soft labels (Improvement D)")
    ap.add_argument("--preprocess", default="none", choices=PREPROCESS_MODES,
                    help="photometric preprocessing (Improvement I)")
    ap.add_argument("--amp", action="store_true",
                    help="fp16 mixed-precision training (big speedup on "
                         "tensor-core GPUs such as the T4)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the resolved plan and exit without training")
    args = ap.parse_args()

    if args.spine and args.soft_labels:
        raise SystemExit("--spine and --soft-labels are mutually exclusive")

    cfg = Config.from_yaml(args.config) if args.config else Config()
    for flag in ("name", "epochs", "lr", "batch_size", "crop_size",
                 "steps_per_epoch", "warmup_epochs", "workers"):
        val = getattr(args, flag)
        if val is not None:
            setattr(cfg, flag, val)
    if args.spine:
        cfg.model.out_channels = 2

    device = get_device()
    print(f"device: {device}  arch: {cfg.model.arch}/{cfg.model.encoder}  "
          f"out_channels: {cfg.model.out_channels}")
    use_amp = args.amp and device.type == "cuda"
    print(f"improvements: ema={args.ema_decay or 'off'} spine={args.spine} "
          f"(w={args.spine_weight}) soft_labels={args.soft_labels} "
          f"preprocess={args.preprocess} amp={use_amp}")

    samples, file_names = load_coco(TRAIN_JSON)
    train_samples, val_samples, val_files = split_by_file(samples, file_names, cfg.val_frac)
    print(f"samples: {len(train_samples)} train / {len(val_samples)} val "
          f"({len(val_files)} held-out observations)")

    augment_fn = build_augment(cfg.augment)
    preprocess_fn = build_preprocess(args.preprocess)
    train_ds, val_ds = build_datasets(cfg, args, train_samples, val_samples,
                                      augment_fn, preprocess_fn)
    print(f"val tiles: {len(val_ds)}")

    if args.dry_run:
        print("dry run: exiting before training")
        return

    train_dl = DataLoader(train_ds, batch_size=cfg.batch_size, num_workers=cfg.workers,
                          persistent_workers=cfg.workers > 0, pin_memory=False)
    val_dl = DataLoader(val_ds, batch_size=cfg.batch_size, num_workers=cfg.workers,
                        persistent_workers=cfg.workers > 0)

    model = build_model(cfg.model).to(device)
    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location="cpu")["model"])
        print(f"resumed weights from {args.resume}")

    criterion = build_loss(cfg.loss).to(device)
    if args.spine:
        criterion = SpineAuxLoss(criterion, spine_weight=args.spine_weight).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.warmup_epochs > 0:
        warmup = torch.optim.lr_scheduler.LinearLR(
            opt, start_factor=0.1, total_iters=cfg.warmup_epochs)
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, cfg.epochs - cfg.warmup_epochs))
        sched = torch.optim.lr_scheduler.SequentialLR(
            opt, [warmup, cosine], milestones=[cfg.warmup_epochs])
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)

    ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0 else None
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out_dir = Path("runs") / cfg.name
    cfg.save(out_dir)
    best_dice = 0.0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0, tr_loss, n = time.time(), 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = criterion(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if cfg.grad_clip_norm > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            scaler.step(opt)
            scaler.update()
            if ema is not None:
                ema.update(model)
            tr_loss += loss.item()
            n += 1
        sched.step()

        # Validate the EMA weights when enabled (they are what we submit).
        eval_model = ema.module if ema is not None else model
        eval_model.eval()
        va_loss, va_dice, m = 0.0, 0.0, 0
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(device), y.to(device)
                logits = eval_model(x)
                va_loss += criterion(logits, y).item()
                va_dice += filament_dice(logits, y)
                m += 1
        va_loss, va_dice = va_loss / m, va_dice / m
        dt = time.time() - t0
        tag = "ema " if ema is not None else ""
        print(f"epoch {epoch:3d}/{cfg.epochs}  train_loss {tr_loss/n:.4f}  "
              f"{tag}val_loss {va_loss:.4f}  {tag}val_dice {va_dice:.4f}  {dt:.0f}s",
              flush=True)

        state = eval_model.state_dict()
        torch.save({"model": state, "epoch": epoch, "val_dice": va_dice,
                    "config": cfg.to_dict()}, out_dir / "last.pt")
        if va_dice > best_dice:
            best_dice = va_dice
            torch.save({"model": state, "epoch": epoch, "val_dice": va_dice,
                        "config": cfg.to_dict()}, out_dir / "best.pt")

    print(f"done. best val dice {best_dice:.4f} -> {out_dir/'best.pt'}")
    if args.spine:
        print("NOTE: spine checkpoint has out_channels=2 — generate submissions "
              "with `python -m improvement.ensemble --ckpts <best.pt>`")


if __name__ == "__main__":
    main()
