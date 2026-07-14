"""Training script for the filament segmentation network.

Supports a two-stage training strategy:

Stage 1 (crop-based)
    Standard training on filament-biased 512x512 crops drawn from the
    full-resolution training images. The :class:`FilamentCropDataset` samples
    random crops with a configurable bias toward crop centers that contain
    filaments. The loss is a configurable weighted sum of Dice, Focal, and
    Tversky losses. The learning rate follows a warmup-then-cosine schedule.
    Best and last checkpoints are saved to ``runs/<name>/``.

Stage 2 (full-frame fine-tuning, optional)
    When ``--full-frame-epochs N`` (or ``Config.full_frame_epochs``) is set,
    training continues for N additional epochs on **full 2048x2048 images**
    (batch size 1, lower learning rate). This eliminates the train-test
    distribution shift caused by sliding-window inference on crops, directly
    addressing fragmentation from tile-boundary artifacts.

Usage::

    python -m src.train                                    # defaults (unet/resnet34)
    python -m src.train --config configs/unet_resnet34.yaml
    python -m src.train --config cfg.yaml --epochs 80 --lr 2e-4
    python -m src.train --config cfg.yaml --full-frame-epochs 5   # enable Stage 2

Every hyperparameter lives in :class:`src.config.Config`; CLI flags override
the loaded config. Checkpoints (last + best validation Dice) and the resolved
config are written to ``runs/<name>/``.
"""

import argparse
import time
from pathlib import Path

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import Config, TRAIN_JSON, TRAIN_IMAGES
from .dataset import FilamentCropDataset, FilamentFullFrameDataset, FilamentValDataset, load_coco, split_by_file, build_augment
from .model import build_model, get_device

LOSSES = {}


def _register_loss(name):
    def deco(fn):
        LOSSES[name] = fn
        return fn
    return deco


@_register_loss("dice")
def _dice(**kw):
    return smp.losses.DiceLoss(mode="binary", **kw)


@_register_loss("focal")
def _focal(alpha=0.25, gamma=2.0, **kw):
    return smp.losses.FocalLoss(mode="binary", alpha=alpha, gamma=gamma, **kw)


@_register_loss("tversky")
def _tversky(alpha=0.3, beta=0.7, **kw):
    return smp.losses.TverskyLoss(mode="binary", alpha=alpha, beta=beta, **kw)


class CompositeLoss(nn.Module):
    """Weighted sum of loss functions.

    Parameters
    ----------
    components : list of (nn.Module, float)
        (loss function, weight) pairs. The overall loss is
        ``sum(w * loss(logits, target) for loss, w in components)``.
    """

    def __init__(self, components):
        super().__init__()
        self.losses = nn.ModuleList([l for l, _ in components])
        self.weights = [w for _, w in components]

    def forward(self, logits, target):
        return sum(w * l(logits, target) for l, w in zip(self.losses, self.weights))


def build_loss(cfg) -> nn.Module:
    components = []
    if cfg.dice_weight:
        components.append((LOSSES["dice"](), cfg.dice_weight))
    if cfg.focal_weight:
        components.append((LOSSES["focal"](alpha=cfg.focal_alpha, gamma=cfg.focal_gamma), cfg.focal_weight))
    if cfg.tversky_weight:
        components.append((LOSSES["tversky"](alpha=cfg.tversky_alpha, beta=cfg.tversky_beta), cfg.tversky_weight))
    if not components:
        components.append((LOSSES["dice"](), 1.0))
    return CompositeLoss(components)


def dice_from_logits(logits, target, thr=0.5, eps=1.0):
    """Soft-thresholded batch Dice for monitoring."""
    pred = (torch.sigmoid(logits) > thr).float()
    inter = (pred * target).sum()
    return ((2 * inter + eps) / (pred.sum() + target.sum() + eps)).item()


def _apply_overrides(cfg: Config, args: argparse.Namespace) -> Config:
    """Map parsed CLI flags onto the Config (only those explicitly set)."""
    mapping = {
        "name": "name", "epochs": "epochs", "crop_size": "crop_size",
        "batch_size": "batch_size", "lr": "lr", "weight_decay": "weight_decay",
        "warmup_epochs": "warmup_epochs", "grad_clip_norm": "grad_clip_norm",
        "val_frac": "val_frac", "workers": "workers", "pos_bias": "pos_bias",
        "steps_per_epoch": "steps_per_epoch", "accum_steps": "accum_steps",
        "full_frame_epochs": "full_frame_epochs", "full_frame_lr": "full_frame_lr",
    }
    for flag, attr in mapping.items():
        val = getattr(args, flag, None)
        if val is not None:
            setattr(cfg, attr, val)
    if args.arch is not None:
        cfg.model.arch = args.arch
    if args.encoder is not None:
        cfg.model.encoder = args.encoder
    if args.decoder_attention is not None:
        cfg.model.decoder_attention = args.decoder_attention
    if args.decoder_channels is not None:
        cfg.model.decoder_channels = tuple(args.decoder_channels)
    if args.decoder_dropout is not None:
        cfg.model.decoder_dropout = args.decoder_dropout
    if args.thr is not None:
        cfg.postprocess.threshold = args.thr
    if args.min_area is not None:
        cfg.postprocess.min_area = args.min_area
    if args.close_kernel is not None:
        cfg.postprocess.close_kernel = args.close_kernel
    if args.tile is not None:
        cfg.inference.tile = args.tile
    if args.overlap is not None:
        cfg.inference.overlap = args.overlap
    if args.focal_weight is not None:
        cfg.loss.focal_weight = args.focal_weight
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="YAML config to load")
    ap.add_argument("--name", default=None)
    ap.add_argument("--arch", default=None)
    ap.add_argument("--encoder", default=None)
    ap.add_argument("--decoder-attention", dest="decoder_attention", default=None)
    ap.add_argument("--decoder-channels", dest="decoder_channels", nargs="+", type=int, default=None)
    ap.add_argument("--decoder-dropout", dest="decoder_dropout", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--steps-per-epoch", dest="steps_per_epoch", type=int, default=None)
    ap.add_argument("--crop-size", dest="crop_size", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--accum-steps", dest="accum_steps", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--weight-decay", dest="weight_decay", type=float, default=None)
    ap.add_argument("--warmup-epochs", dest="warmup_epochs", type=int, default=None)
    ap.add_argument("--grad-clip-norm", dest="grad_clip_norm", type=float, default=None)
    ap.add_argument("--val-frac", type=float, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--pos-bias", dest="pos_bias", type=float, default=None)
    ap.add_argument("--thr", type=float, default=None)
    ap.add_argument("--min-area", type=int, default=None)
    ap.add_argument("--close-kernel", type=int, default=None)
    ap.add_argument("--tile", type=int, default=None)
    ap.add_argument("--overlap", type=int, default=None)
    ap.add_argument("--focal-weight", dest="focal_weight", type=float, default=None)
    ap.add_argument("--full-frame-epochs", dest="full_frame_epochs", type=int, default=None)
    ap.add_argument("--full-frame-lr", dest="full_frame_lr", type=float, default=None)
    ap.add_argument("--resume", default=None, help="checkpoint to resume weights from")
    ap.add_argument("--train-refiner", dest="train_refiner", action="store_true",
                    help="train the CropUNet refiner instead of the main model")
    ap.add_argument("--refiner-epochs", dest="refiner_epochs", type=int, default=8)
    ap.add_argument("--refiner-batch-size", dest="refiner_batch_size", type=int, default=16)
    ap.add_argument("--refiner-lr", dest="refiner_lr", type=float, default=3e-4)
    ap.add_argument("--refiner-crop-size", dest="refiner_crop_size", type=int, default=256)
    ap.add_argument("--refiner-context", dest="refiner_context", type=float, default=1.8)
    ap.add_argument("--refiner-bce-weight", dest="refiner_bce_weight", type=float, default=0.5)
    ap.add_argument("--refiner-dice-weight", dest="refiner_dice_weight", type=float, default=0.5)
    ap.add_argument("--refiner-out", dest="refiner_out", default="runs/refiner")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config) if args.config else Config()
    cfg = _apply_overrides(cfg, args)

    device = get_device()

    # ── Refiner training mode ──────────────────────────────────────────────
    if args.train_refiner:
        from .config import RefinerConfig
        from .refiner import train_refiner
        rc = RefinerConfig(
            epochs=args.refiner_epochs,
            batch_size=args.refiner_batch_size,
            lr=args.refiner_lr,
            crop_size=args.refiner_crop_size,
            context=args.refiner_context,
            bce_weight=args.refiner_bce_weight,
            dice_weight=args.refiner_dice_weight,
            workers=args.workers or cfg.workers,
            val_frac=cfg.val_frac,
        )
        print(f"Training CropUNet refiner: {rc.epochs} epochs, lr={rc.lr:.2e}, "
              f"batch={rc.batch_size}, crop={rc.crop_size}, context={rc.context}")
        best_path = train_refiner(
            TRAIN_JSON, TRAIN_IMAGES, rc, device=device,
            run_dir=args.refiner_out,
        )
        print(f"Refiner training complete. Best checkpoint: {best_path}")
        return

    print(f"device: {device}  arch: {cfg.model.arch}/{cfg.model.encoder}  "
          f"attn: {cfg.model.decoder_attention}")

    samples, file_names = load_coco(TRAIN_JSON)
    train_samples, val_samples, val_files = split_by_file(samples, file_names, cfg.val_frac)
    print(f"samples: {len(train_samples)} train / {len(val_samples)} val "
          f"({len(val_files)} held-out observations)")

    augment_fn = build_augment(cfg.augment)
    train_ds = FilamentCropDataset(
        train_samples, TRAIN_IMAGES, crop=cfg.crop_size,
        length=cfg.steps_per_epoch * cfg.batch_size, pos_bias=cfg.pos_bias,
        augment_fn=augment_fn,
    )
    val_ds = FilamentValDataset(val_samples, TRAIN_IMAGES, crop=cfg.crop_size)
    print(f"val tiles: {len(val_ds)}")

    train_dl = DataLoader(train_ds, batch_size=cfg.batch_size, num_workers=cfg.workers,
                          persistent_workers=cfg.workers > 0, pin_memory=False)
    val_dl = DataLoader(val_ds, batch_size=cfg.batch_size, num_workers=cfg.workers,
                        persistent_workers=cfg.workers > 0)

    model = build_model(cfg.model).to(device)
    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location="cpu")["model"])
        print(f"resumed weights from {args.resume}")

    criterion = build_loss(cfg.loss).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    # Warmup (linear) for the first warmup_epochs, then cosine to 0.
    if cfg.warmup_epochs > 0:
        warmup = torch.optim.lr_scheduler.LinearLR(
            opt, start_factor=0.1, total_iters=cfg.warmup_epochs)
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, cfg.epochs - cfg.warmup_epochs))
        sched = torch.optim.lr_scheduler.SequentialLR(
            opt, [warmup, cosine], milestones=[cfg.warmup_epochs])
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)

    out_dir = Path("runs") / cfg.name
    cfg.save(out_dir)
    history, best_dice = [], 0.0
    accum = max(1, cfg.accum_steps)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0, tr_loss, n = time.time(), 0.0, 0
        opt.zero_grad(set_to_none=True)
        for bi, (x, y) in enumerate(train_dl, 1):
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y) / accum
            loss.backward()
            if bi % accum == 0:
                if cfg.grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
                opt.step()
                opt.zero_grad(set_to_none=True)
            tr_loss += loss.item() * accum
            n += 1
        if n % accum != 0:  # flush trailing partial accumulation
            if cfg.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            opt.step()
            opt.zero_grad(set_to_none=True)
        sched.step()

        model.eval()
        va_loss, va_dice, m = 0.0, 0.0, 0
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                va_loss += criterion(logits, y).item()
                va_dice += dice_from_logits(logits, y)
                m += 1
        va_loss, va_dice = va_loss / m, va_dice / m
        dt = time.time() - t0
        print(f"epoch {epoch:3d}/{cfg.epochs}  train_loss {tr_loss/n:.4f}  "
              f"val_loss {va_loss:.4f}  val_dice {va_dice:.4f}  {dt:.0f}s", flush=True)
        history.append({"epoch": epoch, "train_loss": tr_loss / n,
                        "val_loss": va_loss, "val_dice": va_dice, "sec": dt})

        torch.save({"model": model.state_dict(), "epoch": epoch,
                    "val_dice": va_dice, "config": cfg.to_dict()}, out_dir / "last.pt")
        if va_dice > best_dice:
            best_dice = va_dice
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "val_dice": va_dice, "config": cfg.to_dict()}, out_dir / "best.pt")

    print(f"stage 1 done. best val dice {best_dice:.4f} -> {out_dir/'best.pt'}")

    # --- Stage 2: Full-frame fine-tune ---------------------------------------
    # After crop-based training, fine-tune on full-resolution images to
    # eliminate tile-boundary artifacts that cause fragmentation.
    # Uses batch_size=1 (full 2048x2048 per sample) and a lower LR.
    # No augmentation is applied (the model should learn to predict
    # coherent full-frame segmentations as-is).
    if cfg.full_frame_epochs > 0:
        print(f"\nstage 2: full-frame fine-tune for {cfg.full_frame_epochs} epochs, "
              f"lr={cfg.full_frame_lr:.2e}")
        ff_ds = FilamentFullFrameDataset(train_samples, TRAIN_IMAGES, augment_fn=None)
        ff_val_ds = FilamentFullFrameDataset(val_samples, TRAIN_IMAGES, augment_fn=None)
        ff_dl = DataLoader(ff_ds, batch_size=1, num_workers=cfg.workers,
                           persistent_workers=cfg.workers > 0)
        ff_val_dl = DataLoader(ff_val_ds, batch_size=1, num_workers=cfg.workers,
                               persistent_workers=cfg.workers > 0)
        ff_opt = torch.optim.AdamW(model.parameters(), lr=cfg.full_frame_lr,
                                   weight_decay=cfg.weight_decay)

        for epoch in range(1, cfg.full_frame_epochs + 1):
            model.train()
            t0, tr_loss, n = time.time(), 0.0, 0
            ff_opt.zero_grad(set_to_none=True)
            for x, y in ff_dl:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                if cfg.grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
                ff_opt.step()
                ff_opt.zero_grad(set_to_none=True)
                tr_loss += loss.item()
                n += 1

            model.eval()
            va_loss, va_dice, m = 0.0, 0.0, 0
            with torch.no_grad():
                for x, y in ff_val_dl:
                    x, y = x.to(device), y.to(device)
                    logits = model(x)
                    va_loss += criterion(logits, y).item()
                    va_dice += dice_from_logits(logits, y)
                    m += 1
            va_loss, va_dice = va_loss / m, va_dice / m
            dt = time.time() - t0
            print(f"  ff epoch {epoch:3d}/{cfg.full_frame_epochs}  "
                  f"train_loss {tr_loss/n:.4f}  val_loss {va_loss:.4f}  "
                  f"val_dice {va_dice:.4f}  {dt:.0f}s", flush=True)

            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "val_dice": va_dice, "config": cfg.to_dict()},
                       out_dir / "last.pt")
            if va_dice > best_dice:
                best_dice = va_dice
                torch.save({"model": model.state_dict(), "epoch": epoch,
                            "val_dice": va_dice, "config": cfg.to_dict()},
                           out_dir / "best.pt")

    print(f"done. best val dice {best_dice:.4f} -> {out_dir/'best.pt'}")


if __name__ == "__main__":
    main()
