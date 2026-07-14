import json

with open('best_version.ipynb') as f:
    nb = json.load(f)

cells = nb['cells']

# ── 1. Add pip install for smp after Cell 0 (markdown) ─────────────────
install_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": ["!pip install segmentation-models-pytorch -q"]
}
cells.insert(1, install_cell)

# ── 2. Rewrite Cell 22 (now index 23) - train_detector.py ────────────
# After inserting the pip cell, original Cell 21 becomes index 22
# Let me find the train_detector.py cell by content
for ci, cell in enumerate(cells):
    src = ''.join(cell.get('source', []))
    if '%%writefile /kaggle/working/solar_filaments_final/train_detector.py' in src:
        TRAIN_DETECTOR_IDX = ci
        break

new_train_detector = """%%writefile /kaggle/working/solar_filaments_final/train_detector.py
import os, argparse, random, time
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch, torch.distributed as dist
from pycocotools.coco import COCO
from pycocotools import mask as mask_utils
from scipy.optimize import linear_sum_assignment
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from segmentation_models_pytorch import Unet
from tqdm.auto import tqdm

ROOT = Path("/kaggle/input/competitions/filament-segmentation-2026/MAGFiLO_1.0_Kaggle_2026")
ANN_PATH = ROOT / "train/MAGFiLO_1.0_Annotations_kaggle2026_train.json"
IMAGE_DIR = ROOT / "train/train_images"
WORK_DIR = Path("/kaggle/working/solar_filaments_final")
MANIFEST_PATH = WORK_DIR / "training_manifest.csv"
IMAGE_SIZE = 1024
THRESHOLD = 0.5
MIN_AREA = 60
CLOSE_KERNEL = 7
SEED = 2026
NORM_MEAN = 0.396
NORM_STD = 0.174
cv2.setNumThreads(0)

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed); np.random.seed(seed)

def masks_to_boxes(masks):
    boxes = []
    for mask in masks:
        ys, xs = np.where(mask)
        boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4)

def encode_mask(mask):
    return mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))

def merge_overlaps(masks):
    masks = [np.asarray(mask, dtype=bool) for mask in masks if np.any(mask)]
    if len(masks) < 2:
        return masks
    rles = [encode_mask(mask) for mask in masks]
    adjacency = mask_utils.iou(rles, rles, [0] * len(rles)) > 0
    groups, seen = [], set()
    for start in range(len(masks)):
        if start in seen:
            continue
        stack, group = [start], []
        while stack:
            index = stack.pop()
            if index in seen:
                continue
            seen.add(index); group.append(index)
            stack.extend(np.flatnonzero(adjacency[index]).tolist())
        groups.append(group)
    return [np.logical_or.reduce([masks[index] for index in group]) for group in groups]

def instance_metrics(pred_masks, true_masks):
    p, t = len(pred_masks), len(true_masks)
    if p and t:
        iou = mask_utils.iou([encode_mask(mask) for mask in pred_masks], [encode_mask(mask) for mask in true_masks], [0] * t)
        dice = 2 * iou / (1 + iou + 1e-7)
        rows, cols = linear_sum_assignment(-dice)
        mean_dice = float(dice[rows, cols].sum() / max(p, t))
        tp = int((iou[rows, cols] >= 0.5).sum())
    else:
        mean_dice = float(p == 0 and t == 0); tp = 0
    if p or t:
        shape = pred_masks[0].shape if p else true_masks[0].shape
        pred_union = np.logical_or.reduce(pred_masks) if p else np.zeros(shape, bool)
        true_union = np.logical_or.reduce(true_masks) if t else np.zeros(shape, bool)
        union_dice = float(2 * np.logical_and(pred_union, true_union).sum() / (pred_union.sum() + true_union.sum() + 1e-7))
    else:
        union_dice = 1.0
    precision = tp / p if p else 0.0
    recall = tp / t if t else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"mean_dice": mean_dice, "union_dice": union_dice, "f1_50": f1, "count_error": abs(p - t), "predictions": p}

def extract_instances(prob, thr=THRESHOLD, close_kernel=CLOSE_KERNEL, min_area=MIN_AREA):
    binary = (prob > thr).astype(np.uint8)
    if close_kernel > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel, close_kernel))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)
    n, labels = cv2.connectedComponents(binary, connectivity=8)
    instances = []
    for lbl in range(1, n):
        inst = (labels == lbl).astype(np.uint8)
        if inst.sum() >= min_area:
            instances.append(inst.astype(bool))
    return merge_overlaps(instances) if instances else []

class FilamentDataset(Dataset):
    def __init__(self, records, augment=False):
        self.records = records.reset_index(drop=True)
        self.augment = augment
        self.coco = COCO(str(ANN_PATH))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records.iloc[index]
        image_id = str(row["id"])
        image = cv2.imread(str(IMAGE_DIR / row["file_name"]), cv2.IMREAD_GRAYSCALE)
        image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255

        mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
        for ann in self.coco.imgToAnns[image_id]:
            m = cv2.resize(self.coco.annToMask(ann), (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_NEAREST)
            mask = np.maximum(mask, m.astype(np.float32))

        if self.augment:
            k = np.random.randint(4)
            if k:
                image = np.rot90(image, k).copy()
                mask = np.rot90(mask, k).copy()
            if np.random.rand() < 0.5:
                image = np.fliplr(image).copy()
                mask = np.fliplr(mask).copy()
            if np.random.rand() < 0.70:
                image = image ** np.random.uniform(0.80, 1.25)
            if np.random.rand() < 0.70:
                valid = image > 0.01
                if valid.any():
                    mn = image[valid].mean()
                    a = np.random.uniform(0.85, 1.15)
                    b = np.random.uniform(0.90, 1.10)
                    image = ((image - mn) * a + mn) * b
            if np.random.rand() < 0.15:
                image = cv2.GaussianBlur(image, (0, 0), np.random.uniform(0.30, 0.80))
            image = np.clip(image, 0, 1)

        image = (image - NORM_MEAN) / NORM_STD
        return (torch.from_numpy(np.ascontiguousarray(image)).unsqueeze(0).float(),
                torch.from_numpy(np.ascontiguousarray(mask)).unsqueeze(0).float(),
                str(row["observation_id"]))

def build_model(pretrained=True):
    return Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet" if pretrained else None,
        in_channels=1,
        classes=1,
    )

def combined_loss(logits, masks):
    probs = torch.sigmoid(logits)
    inter = (probs * masks).sum()
    dice = 1.0 - (2.0 * inter + 1e-7) / (probs.sum() + masks.sum() + 1e-7)
    bce = -(masks * torch.log(probs + 1e-7) + (1 - masks) * torch.log(1 - probs + 1e-7))
    focal = (0.25 * (1 - (probs * masks + (1 - probs) * (1 - masks))) ** 2.0 * bce).mean()
    return dice + focal

@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    values = []
    for images, masks, _ in tqdm(loader, desc="Validation", leave=False):
        images = images.to(device, non_blocking=True)
        probs = torch.sigmoid(model(images)).cpu().numpy()
        for i in range(probs.shape[0]):
            pred_instances = extract_instances(probs[i, 0])
            true_instances = [masks[i, 0].numpy().astype(bool)]
            values.append(instance_metrics(pred_instances, true_instances))
    return pd.DataFrame(values).mean().to_dict()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["validation", "final"], default="validation")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    seed_everything(SEED + rank)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    manifest = pd.read_csv(MANIFEST_PATH, dtype={"id": str})
    train_records = manifest if args.mode == "final" else manifest[manifest["split"] == "train"]
    val_records = manifest[manifest["split"] == "val"]

    train_dataset = FilamentDataset(train_records, augment=True)
    sampler = DistributedSampler(train_dataset, shuffle=True, seed=SEED)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=sampler,
                              num_workers=4, pin_memory=True, persistent_workers=True,
                              worker_init_fn=seed_worker)

    val_loader = None
    if rank == 0 and args.mode == "validation":
        val_dataset = FilamentDataset(val_records, augment=False)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size * 2, shuffle=False,
                                num_workers=4, pin_memory=True, persistent_workers=True,
                                worker_init_fn=seed_worker)

    model = DDP(build_model(pretrained=True).to(device), device_ids=[local_rank], broadcast_buffers=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    milestones = sorted({max(1, round(args.epochs * 0.70)), max(2, round(args.epochs * 0.90))})
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.1)
    scaler = torch.amp.GradScaler("cuda")
    history, best_dice = [], -1.0

    for epoch in range(1, args.epochs + 1):
        sampler.set_epoch(epoch)
        model.train()
        totals = torch.zeros(2, device=device)
        started = time.perf_counter()
        progress = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{args.epochs}", disable=rank != 0, leave=False)

        for images, masks, _ in progress:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(images)
                loss = combined_loss(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            totals[0] += loss.detach()
            totals[1] += 1

        dist.all_reduce(totals)
        train_loss = (totals[0] / totals[1]).item()
        metrics = {}

        if rank == 0 and args.mode == "validation":
            metrics = evaluate(model.module, val_loader, device)

        dist.barrier(device_ids=[local_rank])

        if rank == 0:
            row = {"epoch": epoch, "train_loss": train_loss, **metrics,
                   "minutes": (time.perf_counter() - started) / 60}
            history.append(row)
            if args.mode == "validation" and metrics.get("mean_dice", -1) > best_dice:
                best_dice = metrics["mean_dice"]
                torch.save({"epoch": epoch, "model": model.module.state_dict()},
                           WORK_DIR / "best_detector.pt")
            metric_text = f" | Dice {metrics.get('mean_dice', -1):.4f}" if metrics else ""
            print(f"Epoch {epoch:02d}/{args.epochs} | Loss {train_loss:.4f}{metric_text} | {row['minutes']:.1f} min", flush=True)

        scheduler.step()
        dist.barrier(device_ids=[local_rank])

    if rank == 0:
        checkpoint_name = "last_detector.pt" if args.mode == "validation" else "final_detector.pt"
        torch.save({"epoch": args.epochs, "model": model.module.state_dict()},
                   WORK_DIR / checkpoint_name)
        pd.DataFrame(history).to_csv(WORK_DIR / f"{args.mode}_detector_history.csv", index=False)

    dist.destroy_process_group()

if __name__ == "__main__":
    main()"""

cells[TRAIN_DETECTOR_IDX]['source'] = [line + '\n' for line in new_train_detector.split('\n')]

# ── 3. Update Cell 22 (pretrained weights download) ─────────────────────
PRETRAINED_IDX = None
for ci, cell in enumerate(cells):
    src = ''.join(cell.get('source', []))
    if 'MaskRCNN_ResNet50_FPN_V2_Weights' in src:
        PRETRAINED_IDX = ci
        break

new_pretrained = """import segmentation_models_pytorch as smp
from torchvision.models import ResNet18_Weights

_ = smp.Unet(encoder_name="resnet34", encoder_weights="imagenet", in_channels=1, classes=1)
_ = ResNet18_Weights.DEFAULT.get_state_dict(progress=True, check_hash=True)
del _
print("Pretrained weights are cached.")"""

cells[PRETRAINED_IDX]['source'] = [line + '\n' for line in new_pretrained.split('\n')]

# ── 4. Update Cell 23 (torchrun command) ────────────────────────────────
TORCHRUN_IDX = None
for ci, cell in enumerate(cells):
    src = ''.join(cell.get('source', []))
    if 'torchrun' in src and 'train_detector.py' in src:
        TORCHRUN_IDX = ci
        break

new_torchrun = """!torchrun --standalone --nproc_per_node=2 /kaggle/working/solar_filaments_final/train_detector.py --mode validation --epochs 15 --batch-size 8"""

cells[TORCHRUN_IDX]['source'] = [line + '\n' for line in new_torchrun.split('\n')]

# ── 5. Update Cell 23 for final training (torchrun final) ──────────────
for ci, cell in enumerate(cells):
    src = ''.join(cell.get('source', []))
    if 'torchrun' in src and '--mode final' in src:
        new_src = src.replace('--epochs {best_detector_epoch}', '--epochs {best_detector_epoch} --batch-size 8')
        cells[ci]['source'] = [line + '\n' for line in new_src.split('\n')]

# ── 6. Rewrite Cell 24 (validation / calibration) ──────────────────────
VAL_CALIB_IDX = None
for ci, cell in enumerate(cells):
    src = ''.join(cell.get('source', []))
    if 'import sys, json, pickle, importlib' in src and 'train_detector' in src:
        VAL_CALIB_IDX = ci
        break

new_calibration = """import sys, json, pickle, importlib
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch
from pycocotools import mask as mask_utils
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

sys.path.insert(0, str(WORK_DIR))
import train_detector as detector
importlib.reload(detector)

def encode_mask(mask):
    return mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))

_reference_cache = {}
def annotation_rles(record_id, size):
    key = (str(record_id), size)
    if key not in _reference_cache:
        masks = []
        for annotation in coco.imgToAnns[str(record_id)]:
            mask = coco.annToMask(annotation)
            if mask.shape != (size, size):
                mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
            if np.any(mask):
                masks.append(encode_mask(mask))
        _reference_cache[key] = masks
    return _reference_cache[key]

def build_reference_maps(rows, size):
    selected, all_references = {}, {}
    record_ids = records_df.groupby("file_name")["id"].apply(list).to_dict()
    for row in tqdm(rows.itertuples(index=False), total=len(rows), desc=f"Building {size}px references"):
        observation_id = str(row.observation_id)
        selected[observation_id] = [annotation_rles(str(row.id), size)]
        all_references[observation_id] = [annotation_rles(str(record_id), size) for record_id in record_ids[row.file_name]]
    return selected, all_references

def score_rles(predictions, targets):
    p, t = len(predictions), len(targets)
    if p and t:
        iou = mask_utils.iou(predictions, targets, [0] * t)
        dice = 2 * iou / (1 + iou + 1e-7)
        rows, cols = linear_sum_assignment(-dice)
        matched_dice, matched_iou = dice[rows, cols], iou[rows, cols]
        mean_dice = float(matched_dice.sum() / max(p, t))
        mean_iou = float(matched_iou.sum() / max(p, t))
        tp = int((matched_iou >= 0.5).sum())
    else:
        mean_dice = mean_iou = float(p == 0 and t == 0)
        tp = 0
    if p and t:
        pred_union, target_union = mask_utils.merge(predictions), mask_utils.merge(targets)
        intersection = float(mask_utils.area(mask_utils.merge([pred_union, target_union], intersect=True)))
        union_dice = 2 * intersection / (mask_utils.area(pred_union) + mask_utils.area(target_union) + 1e-7)
    else:
        union_dice = float(p == 0 and t == 0)
    precision = tp / p if p else 0.0
    recall = tp / t if t else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"mean_dice": mean_dice, "mean_iou": mean_iou, "union_dice": union_dice, "f1_50": f1, "count_error": abs(p - t), "predictions": p}

def evaluate_prediction_map(predictions, references):
    rows = []
    for observation_id, annotation_sets in references.items():
        reference_scores = [score_rles(predictions.get(observation_id, []), target) for target in annotation_sets]
        rows.append(pd.DataFrame(reference_scores).mean().to_dict())
    return pd.DataFrame(rows).mean().to_dict()

val_rows = manifest[manifest["split"] == "val"].reset_index(drop=True)
selected_refs_1024, all_refs_1024 = build_reference_maps(val_rows, 1024)

val_dataset = detector.FilamentDataset(val_rows, augment=False)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=2, pin_memory=True, persistent_workers=True, worker_init_fn=detector.seed_worker)

device = torch.device("cuda:0")
detector_model = detector.build_model(pretrained=False).to(device)
checkpoint = torch.load(WORK_DIR / "best_detector.pt", map_location=device, weights_only=False)
detector_model.load_state_dict(checkpoint["model"])
detector_model.eval()

threshold_grid = [0.30, 0.40, 0.50, 0.60, 0.70]
close_kernel_grid = [0, 7]
calibration_rows = []

all_probs = {}
with torch.inference_mode():
    for images, masks, observation_ids in tqdm(val_loader, desc="Caching U-Net predictions"):
        images = images.to(device, non_blocking=True)
        probs = torch.sigmoid(detector_model(images)).cpu().numpy()[:, 0]
        for i, obs_id in enumerate(observation_ids):
            all_probs[obs_id] = probs[i]

for threshold in tqdm(threshold_grid, desc="Calibrating thresholds"):
    for close_kernel in close_kernel_grid:
        preds = {}
        for obs_id, prob in all_probs.items():
            instances = detector.extract_instances(prob, thr=threshold, close_kernel=close_kernel, min_area=60)
            if instances:
                preds[obs_id] = [encode_mask(m) for m in instances]
            else:
                preds[obs_id] = []
        selected_metrics = evaluate_prediction_map(preds, selected_refs_1024)
        all_metrics = evaluate_prediction_map(preds, all_refs_1024)
        calibration_rows.append({
            "threshold": threshold, "close_kernel": close_kernel,
            "selected_dice": selected_metrics["mean_dice"],
            "all_dice": all_metrics["mean_dice"],
            "all_union_dice": all_metrics["union_dice"],
            "all_f1_50": all_metrics["f1_50"],
            "count_error": all_metrics["count_error"],
            "predictions": all_metrics["predictions"],
        })

calibration = pd.DataFrame(calibration_rows)
calibration["selection_score"] = (calibration["selected_dice"] + calibration["all_dice"]) / 2
best_row = calibration.sort_values(["selection_score", "all_f1_50"], ascending=False).iloc[0]
best_threshold = float(best_row["threshold"])
best_close_kernel = int(best_row["close_kernel"])

# Re-generate best predictions at optimal params
best_detector_predictions = {}
for obs_id, prob in all_probs.items():
    instances = detector.extract_instances(prob, thr=best_threshold, close_kernel=best_close_kernel, min_area=60)
    best_detector_predictions[obs_id] = [encode_mask(m) for m in instances] if instances else []

calibration.to_csv(WORK_DIR / "detector_calibration.csv", index=False)
with open(WORK_DIR / "best_detector_predictions_1024.pkl", "wb") as file:
    pickle.dump(best_detector_predictions, file)
with open(WORK_DIR / "detector_thresholds.json", "w") as file:
    json.dump({"threshold": best_threshold, "close_kernel": best_close_kernel}, file, indent=2)

display(calibration.sort_values("selection_score", ascending=False).head(10).round(3))
print(f"Best U-Net thresholds: threshold={best_threshold:.2f}, close_kernel={best_close_kernel}")

del detector_model
torch.cuda.empty_cache()"""

cells[VAL_CALIB_IDX]['source'] = [line + '\n' for line in new_calibration.split('\n')]

# ── 7. Update Cell 30 (final configuration dict) ─────────────────────────
for ci, cell in enumerate(cells):
    src = ''.join(cell.get('source', []))
    if 'detector_thresholds["score_threshold"]' in src:
        new_src = src.replace('"score_threshold": detector_thresholds["score_threshold"]',
                              '"threshold": detector_thresholds["threshold"]')
        new_src = new_src.replace('"mask_threshold": detector_thresholds["mask_threshold"]',
                                  '"close_kernel": detector_thresholds["close_kernel"]')
        new_src = new_src.replace('"overlap_merge": True',
                                  '"overlap_merge": True, "min_area": 60')
        cells[ci]['source'] = [line + '\n' for line in new_src.split('\n')]

# ── 8. Rewrite Cell 32 (final inference) ─────────────────────────────────
FINAL_INFER_IDX = None
for ci, cell in enumerate(cells):
    src = ''.join(cell.get('source', []))
    if 'final_detector = detector.build_model' in src and 'test' in src.lower():
        FINAL_INFER_IDX = ci
        break

new_final_infer = """import json, pickle
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch
from pycocotools import mask as mask_utils
from tqdm.auto import tqdm

with open(WORK_DIR / "final_configuration.json") as file:
    final_configuration = json.load(file)

device = torch.device("cuda:0")
final_detector = detector.build_model(pretrained=False).to(device)
detector_checkpoint = torch.load(WORK_DIR / "final_detector.pt", map_location=device, weights_only=False)
final_detector.load_state_dict(detector_checkpoint["model"])
final_detector.eval()

final_refiner = None
if final_configuration["use_refiner"]:
    final_refiner = CropUNet(pretrained=False).to(device)
    refiner_checkpoint = torch.load(WORK_DIR / "final_refiner.pt", map_location=device, weights_only=False)
    final_refiner.load_state_dict(refiner_checkpoint["model"])
    final_refiner.eval()

threshold = final_configuration["threshold"]
close_kernel = final_configuration.get("close_kernel", 7)
min_area = final_configuration.get("min_area", 60)
refiner_threshold = final_configuration.get("refiner_threshold", 0.85)
NORM_MEAN, NORM_STD = 0.396, 0.174

test_files = sorted(path for path in TEST_DIR.iterdir() if path.suffix.lower() in {".jpeg", ".jpg", ".png"})
test_predictions = {}

with torch.inference_mode():
    for image_path in tqdm(test_files, desc="Predicting test images"):
        observation_id = image_path.stem
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        height, width = image.shape

        # Run U-Net at 1024x1024, then upsample probability map
        resized = cv2.resize(image, (1024, 1024), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        tensor = torch.from_numpy(((resized - NORM_MEAN) / NORM_STD)).unsqueeze(0).unsqueeze(0).to(device)
        prob = torch.sigmoid(final_detector(tensor)).cpu().numpy()[0, 0]

        # Upsample probability to full resolution and extract instances
        prob_full = cv2.resize(prob, (width, height), interpolation=cv2.INTER_LINEAR)
        detector_instances = detector.extract_instances(prob_full, thr=threshold, close_kernel=close_kernel, min_area=min_area)

        if not detector_instances:
            test_predictions[observation_id] = []
            continue

        full_detector_masks, crops, bounds = [], [], []
        for mask in detector_instances:
            x0, y0, x1, y1 = square_bounds(mask)
            full_detector_masks.append(mask)
            bounds.append((x0, y0, x1, y1))
            crops.append(cv2.resize(image[y0:y1, x0:x1], (256, 256), interpolation=cv2.INTER_LINEAR))

        prediction_rles = []
        if final_refiner is not None and crops:
            crop_tensor = torch.from_numpy(np.stack(crops)).float().unsqueeze(1).repeat(1, 3, 1, 1).to(device) / 255
            probabilities = final_refiner(crop_tensor).sigmoid().cpu().numpy()[:, 0]

            for full_detector_mask, probability, (x0, y0, x1, y1) in zip(full_detector_masks, probabilities, bounds):
                crop_mask = cv2.resize(probability, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR) >= refiner_threshold
                if np.any(crop_mask):
                    full_mask = np.zeros((height, width), dtype=np.uint8)
                    full_mask[y0:y1, x0:x1] = crop_mask
                    prediction_rles.append(encode_mask(full_mask))
                else:
                    prediction_rles.append(encode_mask(full_detector_mask))
        else:
            prediction_rles = [encode_mask(mask) for mask in full_detector_masks]

        prediction_rles = merge_overlapping_rles(prediction_rles)
        prediction_rles.sort(key=lambda rle: (float(mask_utils.toBbox(rle)[1]), float(mask_utils.toBbox(rle)[0])))
        test_predictions[observation_id] = prediction_rles

with open(WORK_DIR / "test_predictions_2048.pkl", "wb") as file:
    pickle.dump(test_predictions, file)

del final_detector, final_refiner
torch.cuda.empty_cache()"""

cells[FINAL_INFER_IDX]['source'] = [line + '\n' for line in new_final_infer.split('\n')]

# ── 9. Write output notebook ────────────────────────────────────────────
with open('best_version_unet.ipynb', 'w') as f:
    json.dump(nb, f, indent=1)

print(f"Created best_version_unet.ipynb")
print(f"Total cells: {len(cells)}")
print(f"Modified cells: train_detector.py(idx={TRAIN_DETECTOR_IDX}), weights(idx={PRETRAINED_IDX}), "
      f"torchrun(idx={TORCHRUN_IDX}), calibration(idx={VAL_CALIB_IDX}), inference(idx={FINAL_INFER_IDX})")
