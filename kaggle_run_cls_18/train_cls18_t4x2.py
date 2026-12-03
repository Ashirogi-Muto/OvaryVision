#!/usr/bin/env python3
"""OvaryVision High-Throughput 18-Run Classification Benchmark for Kaggle 2x T4 GPU.

Combines full methodological parity with `scripts/colab_train_classification_models.py`
and `src/ovaryvision/` (Arm A/B/C caliper preprocessing, group-stratified 3-seed splits,
Focal Loss gamma=2.0, AMP mixed precision, validation-only temperature scaling) with:
  1. Multi-core ProcessPoolExecutor 3-arm preprocessing & one-time 256x256 pre-sizing.
  2. One-shot ImageNet backbone cache warm-up prior to multi-GPU worker spawn.
  3. Longest-Processing-Time-First dynamic task queue across all CUDA GPUs (2x T4).
  4. Per-worker in-RAM 256x256 image caching to eliminate repeated disk decode bottlenecks.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ProcessPoolExecutor
import contextlib
import csv
import gzip
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import random
import sys
import time
import traceback
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_opening, generate_binary_structure, label
from scipy.optimize import minimize_scalar
from scipy.special import expit

try:
    import cv2

    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from torchvision import models, transforms

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

# Populated directly from data/manifests/mmotu_split_seed{42,1337,2026}.csv
EMBEDDED_SPLITS: Dict[int, str] = {
    42: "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",
    1337: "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",
    2026: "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",
}


def unpack_split_manifest(seed: int) -> List[Dict[str, str]]:
    """Decompress the embedded group-stratified split manifest for a given seed."""
    if seed not in EMBEDDED_SPLITS:
        raise ValueError(f"No embedded split manifest for seed {seed}")
    raw_csv = gzip.decompress(base64.b64decode(EMBEDDED_SPLITS[seed])).decode("utf-8")
    return list(csv.DictReader(io.StringIO(raw_csv)))


def locate_dataset_dir() -> Path:
    """Locate MMOTU OTU_2d/images across Kaggle input mounts or local workspace."""
    input_root = Path("/kaggle/input")
    if input_root.is_dir():
        for p in input_root.rglob("images"):
            if "otu_2d" in str(p).lower() and p.is_dir() and any(p.glob("*.JPG")):
                print(f"Located OTU_2d images directory: {p}", flush=True)
                return p
        for p in input_root.rglob("1.JPG"):
            if "otu_2d" in str(p).lower():
                print(f"Located OTU_2d images parent via 1.JPG: {p.parent}", flush=True)
                return p.parent

    local_path = Path("data/raw/mmotu/images")
    if local_path.is_dir() and any(local_path.iterdir()):
        print(f"Located local images directory: {local_path}", flush=True)
        return local_path

    raise FileNotFoundError("Could not locate OTU_2d images directory.")


# ---------------------------------------------------------------------------
# Exact OvaryVision caliper extraction & 3-arm preprocessing
# ---------------------------------------------------------------------------
def extract_caliper_candidate_mask(
    image_array: np.ndarray,
    intensity_threshold: int = 240,
    min_line_length: int = 12,
) -> Tuple[np.ndarray, List[str]]:
    gray = np.mean(image_array, axis=2).astype(np.uint8) if image_array.ndim == 3 else image_array.astype(np.uint8)
    bright = gray >= intensity_threshold

    h_kernel = np.ones((1, min_line_length), dtype=bool)
    v_kernel = np.ones((min_line_length, 1), dtype=bool)
    caliper_lines = binary_opening(bright, structure=h_kernel) | binary_opening(bright, structure=v_kernel)

    labeled, num_features = label(bright)
    text_mask = np.zeros_like(bright)
    for feat_id in range(1, num_features + 1):
        feat_mask = labeled == feat_id
        feat_size = int(np.sum(feat_mask))
        if 15 <= feat_size <= 450:
            text_mask |= feat_mask

    categories: List[str] = []
    if np.any(caliper_lines):
        categories.append("caliper_crosshair")
    if np.any(text_mask):
        categories.append("annotation_text")
    return (caliper_lines | text_mask).astype(np.uint8), categories


def dilate_binary_mask(mask: np.ndarray, radius: int = 2) -> np.ndarray:
    if radius <= 0:
        return (mask > 0).astype(bool)
    struct = generate_binary_structure(2, 1)
    return binary_dilation(mask > 0, structure=struct, iterations=radius)


def apply_arm_b_telea(image: np.ndarray, mask: np.ndarray, inpaint_radius: int = 3, dilation_radius: int = 2) -> np.ndarray:
    if not np.any(mask):
        return image.copy()
    dilated = dilate_binary_mask(mask, radius=dilation_radius)
    if HAS_CV2:
        mask_u8 = dilated.astype(np.uint8) * 255
        reconstructed = cv2.inpaint(image, mask_u8, inpaint_radius, cv2.INPAINT_TELEA)
    else:
        reconstructed = apply_arm_c_zero(image, mask, fill_value=128, dilation_radius=dilation_radius)
    out = image.copy()
    out[dilated] = reconstructed[dilated]
    return out


def apply_arm_c_zero(image: np.ndarray, mask: np.ndarray, fill_value: int = 0, dilation_radius: int = 2) -> np.ndarray:
    if not np.any(mask):
        return image.copy()
    dilated = dilate_binary_mask(mask, radius=dilation_radius)
    out = image.copy()
    out[dilated] = fill_value
    return out


def _preprocess_one_worker(task_args: Tuple[str, str, int, Tuple[str, ...]]) -> Tuple[str, bool]:
    img_path_str, prep_root_str, size, selected_arms = task_args
    img_path = Path(img_path_str)
    prep_root = Path(prep_root_str)
    stem = img_path.stem

    targets = {arm: prep_root / arm / f"{stem}.png" for arm in selected_arms}
    if all(p.is_file() for p in targets.values()):
        return stem, False

    with Image.open(img_path) as im:
        arr = np.array(im.convert("RGB"))

    need_mask = any(arm in selected_arms for arm in ("arm_b_inpainted", "arm_c_masked"))
    mask = extract_caliper_candidate_mask(arr)[0] if need_mask else None
    has_art = bool(mask is not None and np.any(mask))

    resample = Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR
    for arm, out_path in targets.items():
        if out_path.is_file():
            continue
        if arm == "arm_a_raw" or not has_art:
            arr_out = arr
        elif arm == "arm_b_inpainted":
            arr_out = apply_arm_b_telea(arr, mask, inpaint_radius=3, dilation_radius=2)
        elif arm == "arm_c_masked":
            arr_out = apply_arm_c_zero(arr, mask, fill_value=0, dilation_radius=2)
        else:
            raise ValueError(f"Unknown arm: {arm}")
        Image.fromarray(arr_out).resize((size, size), resample=resample).save(out_path, compress_level=1)
    return stem, has_art


def prepare_all_arms_parallel(
    raw_dir: Path,
    prep_root: Path,
    resolution: int = 256,
    selected_arms: Tuple[str, ...] = ("arm_a_raw", "arm_b_inpainted", "arm_c_masked"),
) -> None:
    """Preprocess all scans into selected arms at 256x256 in parallel across CPU cores."""
    for arm in selected_arms:
        (prep_root / arm).mkdir(parents=True, exist_ok=True)

    raw_files = sorted(
        list(raw_dir.glob("*.JPG")) + list(raw_dir.glob("*.jpg")) + list(raw_dir.glob("*.png"))
    )
    if not raw_files:
        raise FileNotFoundError(f"No image files found in {raw_dir}")

    workers = min(max(os.cpu_count() or 2, 1), 4)
    print(f"[prep] Parallel preprocessing {len(raw_files)} scans for {selected_arms} -> {resolution}x{resolution} across {workers} CPUs...", flush=True)
    t0 = time.time()
    tasks = [(str(p), str(prep_root), resolution, selected_arms) for p in raw_files]
    hits = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for idx, (_, has_art) in enumerate(pool.map(_preprocess_one_worker, tasks, chunksize=24), 1):
            if has_art:
                hits += 1
            if idx % 500 == 0 or idx == len(tasks):
                print(f"[prep]   {idx}/{len(tasks)} done in {time.time() - t0:.1f}s", flush=True)
    print(f"[prep] Finished in {time.time() - t0:.1f}s (calipers detected in {hits} newly processed scans).", flush=True)


# ---------------------------------------------------------------------------
# Calibration & metrics (exact OvaryVision parity)
# ---------------------------------------------------------------------------
def compute_roc_auc_numpy(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    _, idx, counts = np.unique(scores[order], return_index=True, return_counts=True)
    for i, c in zip(idx, counts):
        if c > 1:
            ranks[order[i : i + c]] = np.mean(np.arange(i + 1, i + c + 1))
    u_stat = np.sum(ranks[labels == 1]) - (len(pos) * (len(pos) + 1)) / 2.0
    return float(u_stat / (len(pos) * len(neg)))


def binary_nll_from_logits(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    t = max(temperature, 1e-4)
    z = logits / t
    max_val = np.maximum(z, 0.0)
    return float(np.mean(max_val - z * labels + np.log1p(np.exp(-np.abs(z)))))


def fit_temperature_scaling(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    logits = np.asarray(val_logits, dtype=np.float64)
    labels = np.asarray(val_labels, dtype=np.float64)
    res = minimize_scalar(lambda t: binary_nll_from_logits(logits, labels, t), bounds=(0.05, 10.0), method="bounded")
    return float(res.x) if res.success else 1.0


def compute_uniform_ece(probs: np.ndarray, labels: np.ndarray, num_bins: int = 10) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    n = len(probs)
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    for i in range(num_bins):
        low, high = edges[i], edges[i + 1]
        in_bin = (probs >= low) & (probs <= high) if i == num_bins - 1 else (probs >= low) & (probs < high)
        count = int(np.sum(in_bin))
        if count > 0:
            ece += (count / n) * abs(float(np.mean(y[in_bin])) - float(np.mean(probs[in_bin])))
    return float(ece)


def compute_brier(probs: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean((np.asarray(probs, dtype=np.float64) - np.asarray(labels, dtype=np.float64)) ** 2))


# ---------------------------------------------------------------------------
# Model, loss, dataset & training loop
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class FocalLoss(nn.Module):
    def __init__(self, alpha: Optional[torch.Tensor] = None, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, reduction="none", weight=self.alpha)
        pt = torch.exp(-ce)
        return (((1.0 - pt) ** self.gamma) * ce).mean()


def build_backbone(backbone: str, num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    name = backbone.lower().strip()
    if name == "convnext_small":
        w = models.ConvNeXt_Small_Weights.DEFAULT if pretrained else None
        m = models.convnext_small(weights=w)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, num_classes)
        return m
    if name == "efficientnet_b3":
        w = models.EfficientNet_B3_Weights.DEFAULT if pretrained else None
        m = models.efficientnet_b3(weights=w)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        return m
    raise ValueError(f"Unsupported backbone: {backbone}")


class CachedArmDataset(Dataset):
    """Dataset backed by an in-RAM dict of pre-resized 256x256 RGB PIL Images."""

    def __init__(
        self,
        records: List[Dict[str, str]],
        image_cache: Dict[str, Image.Image],
        transform: transforms.Compose,
    ) -> None:
        self.records = records
        self.image_cache = image_cache
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        rec = self.records[idx]
        image_id = str(rec["image_id"])
        img = self.image_cache[image_id]
        tensor = self.transform(img)
        return tensor, int(rec["diagnostic_label"]), image_id


def _load_arm_into_ram(arm_dir: Path) -> Dict[str, Image.Image]:
    cache: Dict[str, Image.Image] = {}
    for p in sorted(arm_dir.glob("*.png")):
        with Image.open(p) as im:
            cache[p.stem] = im.convert("RGB")
    return cache


def _amp_context(use_cuda: bool):
    if not use_cuda:
        return contextlib.nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=True)
    return torch.cuda.amp.autocast(enabled=True)


def _make_grad_scaler(use_cuda: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=use_cuda)
    return torch.cuda.amp.GradScaler(enabled=use_cuda)


def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    model.eval()
    logits_list: List[np.ndarray] = []
    labels_list: List[int] = []
    ids_list: List[str] = []
    use_cuda = device.type == "cuda"
    with torch.no_grad():
        for images, labels, ids in loader:
            images = images.to(device, non_blocking=use_cuda)
            with _amp_context(use_cuda):
                out = model(images)
            logits_list.append(out.float().cpu().numpy())
            labels_list.extend(labels.numpy().tolist())
            ids_list.extend(ids)
    raw_logits = np.concatenate(logits_list, axis=0)
    bin_logits = raw_logits[:, 1] - raw_logits[:, 0]
    return bin_logits, raw_logits, np.array(labels_list, dtype=int), ids_list


def run_single_training_job(
    arm: str,
    backbone: str,
    seed: int,
    image_cache: Dict[str, Image.Image],
    out_root: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    pretrained: bool = True,
) -> Dict[str, object]:
    set_seed(seed)
    run_name = f"{arm}_{backbone}_seed{seed}"
    run_dir = out_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "best_model.pth"
    metrics_path = run_dir / "metrics.json"

    if ckpt_path.is_file() and metrics_path.is_file():
        print(f"[{device}] Skipping existing {run_name}", flush=True)
        with open(metrics_path, "r", encoding="utf-8") as f:
            return json.load(f)

    manifest_records = unpack_split_manifest(seed)
    train_recs, val_recs, test_recs = [], [], []
    for row in manifest_records:
        if str(row["image_id"]) not in image_cache:
            continue
        role = row["split_role"].lower().strip()
        if role == "train":
            train_recs.append(row)
        elif role == "val":
            val_recs.append(row)
        elif role in ("test_internal", "test", "test_external"):
            test_recs.append(row)

    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    use_cuda = device.type == "cuda"
    # Images are already 256x256 in RAM inside this worker, so num_workers=0 avoids spawn IPC overhead
    train_loader = DataLoader(
        CachedArmDataset(train_recs, image_cache, train_tf),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=use_cuda,
    )
    val_loader = DataLoader(
        CachedArmDataset(val_recs, image_cache, eval_tf),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=use_cuda,
    )
    test_loader = DataLoader(
        CachedArmDataset(test_recs, image_cache, eval_tf),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=use_cuda,
    )

    train_labels = [int(r["diagnostic_label"]) for r in train_recs]
    n_train = len(train_labels)
    n_pos = sum(train_labels)
    n_neg = n_train - n_pos
    alpha = torch.tensor(
        [n_train / (2.0 * max(n_neg, 1)), n_train / (2.0 * max(n_pos, 1))],
        dtype=torch.float32,
    ).to(device)

    model = build_backbone(backbone, num_classes=2, pretrained=pretrained).to(device)
    criterion = FocalLoss(alpha=alpha, gamma=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-6)
    scaler = _make_grad_scaler(use_cuda)

    best_val_auc = -1.0
    best_epoch = 0
    patience_counter = 0
    t0 = time.time()

    print(f"[{device}] START {run_name} (Train={len(train_recs)}, Val={len(val_recs)}, Test={len(test_recs)})", flush=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels, _ in train_loader:
            images = images.to(device, non_blocking=use_cuda)
            labels = labels.to(device, non_blocking=use_cuda)
            optimizer.zero_grad(set_to_none=True)
            with _amp_context(use_cuda):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item()) * len(labels)

        scheduler.step()
        train_loss = running_loss / max(len(train_recs), 1)
        val_bin_logits, _, val_y, _ = evaluate_loader(model, val_loader, device)
        val_probs = expit(val_bin_logits)
        val_auc = compute_roc_auc_numpy(val_probs, val_y)

        if epoch == 1 or epoch % 5 == 0 or val_auc > best_val_auc:
            print(f"[{device}]   {run_name} Ep {epoch:02d}/{epochs:02d} | Loss={train_loss:.4f} | Val AUROC={val_auc:.4f}", flush=True)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch
            patience_counter = 0
            cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(cpu_state, ckpt_path)
        else:
            patience_counter += 1
            if patience_counter >= 10:
                print(f"[{device}]   {run_name} early stop @ ep {epoch} (best ep={best_epoch}, Val AUROC={best_val_auc:.4f})", flush=True)
                break

    train_time = time.time() - t0
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state)

    val_bin_logits, _, val_y, _ = evaluate_loader(model, val_loader, device)
    optimal_t = fit_temperature_scaling(val_bin_logits, val_y)

    test_bin_logits, test_raw_logits, test_y, test_ids = evaluate_loader(model, test_loader, device)
    uncal_probs = expit(test_bin_logits)
    cal_probs = expit(test_bin_logits / max(optimal_t, 1e-4))
    test_auc = compute_roc_auc_numpy(cal_probs, test_y)
    test_brier = compute_brier(cal_probs, test_y)
    cal_ece = compute_uniform_ece(cal_probs, test_y, num_bins=10)
    uncal_ece = compute_uniform_ece(uncal_probs, test_y, num_bins=10)
    preds = (cal_probs >= 0.5).astype(int)

    with open(run_dir / "predictions.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "image_id", "true_label", "raw_logit_0", "raw_logit_1", "binary_logit",
            "uncalibrated_prob", "calibrated_prob", "predicted_class", "arm", "backbone", "seed",
        ])
        for img_id, yt, (l0, l1), bl, pu, pc, pr in zip(
            test_ids, test_y, test_raw_logits, test_bin_logits, uncal_probs, cal_probs, preds
        ):
            w.writerow([img_id, int(yt), f"{l0:.5f}", f"{l1:.5f}", f"{bl:.5f}", f"{pu:.5f}", f"{pc:.5f}", int(pr), arm, backbone, seed])

    summary: Dict[str, object] = {
        "arm": arm,
        "backbone": backbone,
        "seed": seed,
        "resolution": 256,
        "normalization": "imagenet",
        "best_epoch": int(best_epoch),
        "best_val_auroc": round(float(best_val_auc), 6),
        "optimal_temperature": round(float(optimal_t), 6),
        "test_auroc": round(float(test_auc), 6),
        "test_ece_uncalibrated": round(float(uncal_ece), 6),
        "test_ece_calibrated": round(float(cal_ece), 6),
        "test_brier_calibrated": round(float(test_brier), 6),
        "training_time_seconds": round(float(train_time), 2),
        "gpu_device": torch.cuda.get_device_name(device) if use_cuda else "cpu",
        "weights_only_safe": True,
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[{device}] DONE {run_name} in {train_time:.1f}s | Ep={best_epoch} | T*={optimal_t:.3f} | "
        f"Test AUROC={test_auc:.4f} | ECE={cal_ece:.4f}",
        flush=True,
    )
    return summary


def _gpu_worker_loop(
    gpu_idx: int,
    job_queue: mp.Queue,
    result_queue: mp.Queue,
    prep_root_str: str,
    out_root_str: str,
    epochs: int,
    batch_size: int,
    lr: float,
    pretrained: bool,
) -> None:
    torch.set_num_threads(2)
    if torch.cuda.is_available() and gpu_idx >= 0:
        torch.cuda.set_device(gpu_idx)
        device = torch.device(f"cuda:{gpu_idx}")
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
        print(f"[worker-{gpu_idx}] Initialized on {torch.cuda.get_device_name(gpu_idx)}", flush=True)
    else:
        device = torch.device("cpu")
        print(f"[worker-{gpu_idx}] Initialized on CPU", flush=True)

    prep_root = Path(prep_root_str)
    out_root = Path(out_root_str)
    arm_ram_caches: Dict[str, Dict[str, Image.Image]] = {}

    try:
        while True:
            job = job_queue.get()
            if job is None:
                break

            arm, backbone, seed = job
            if arm not in arm_ram_caches:
                t_load = time.time()
                arm_ram_caches[arm] = _load_arm_into_ram(prep_root / arm)
                print(
                    f"[worker-{gpu_idx}] Cached {len(arm_ram_caches[arm])} 256x256 images for {arm} in {time.time() - t_load:.2f}s",
                    flush=True,
                )

            summary = run_single_training_job(
                arm=arm,
                backbone=backbone,
                seed=seed,
                image_cache=arm_ram_caches[arm],
                out_root=out_root,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                device=device,
                pretrained=pretrained,
            )
            result_queue.put(("ok", summary))
    except BaseException:
        result_queue.put(("err", traceback.format_exc()))
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="OvaryVision 18-Run 2x T4 Parallel Trainer")
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--temp-dir", type=Path, default=Path("/kaggle/temp/prep_256"))
    parser.add_argument("--output-dir", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--arms", type=str, default=os.environ.get("OVARYVISION_ARMS", "arm_a_raw,arm_b_inpainted,arm_c_masked"))
    parser.add_argument("--max-runs", type=int, default=18, help="Optional cap for smoke testing")
    parser.add_argument("--no-pretrained", action="store_true", help="Offline smoke test mode without downloading ImageNet weights")
    parser.add_argument("--simulate-multiworker", type=int, default=0, help="Force N spawned CPU workers for testing queue scheduling")
    args = parser.parse_args()

    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required to run classification training.")

    valid_arms = ("arm_a_raw", "arm_b_inpainted", "arm_c_masked")
    arms = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    for a in arms:
        if a not in valid_arms:
            raise ValueError(f"Unsupported arm '{a}', expected subset of {valid_arms}")

    t_suite = time.time()
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    print("=" * 72, flush=True)
    print(f"OVARYVISION CLASSIFICATION BENCHMARK | Arms: {arms} | GPUs detected: {n_gpus}", flush=True)
    for g in range(n_gpus):
        print(f"  GPU {g}: {torch.cuda.get_device_name(g)}", flush=True)
    print("=" * 72, flush=True)

    raw_dir = args.raw_dir if args.raw_dir is not None else locate_dataset_dir()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prepare_all_arms_parallel(raw_dir, args.temp_dir, resolution=256, selected_arms=arms)

    # Pre-download ImageNet weights once sequentially before spawning GPU workers
    if not args.no_pretrained:
        for bb in ("convnext_small", "efficientnet_b3"):
            print(f"[warmup] Ensuring cached pretrained weights for {bb}...", flush=True)
            _ = build_backbone(bb, num_classes=2, pretrained=True)

    # Longest-Processing-Time-First order: convnext_small first, efficientnet_b3 second
    backbones = ("convnext_small", "efficientnet_b3")
    seeds = (42, 1337, 2026)
    jobs: List[Tuple[str, str, int]] = [
        (arm, bb, seed)
        for bb in backbones
        for arm in arms
        for seed in seeds
    ][: args.max_runs]

    pretrained = not args.no_pretrained
    all_results: List[Dict[str, object]] = []
    worker_count = n_gpus if n_gpus >= 2 else args.simulate_multiworker

    if worker_count >= 2:
        ctx = mp.get_context("spawn")
        job_q = ctx.Queue()
        res_q = ctx.Queue()
        for j in jobs:
            job_q.put(j)
        for _ in range(worker_count):
            job_q.put(None)

        procs = [
            ctx.Process(
                target=_gpu_worker_loop,
                args=(
                    gpu_idx if n_gpus >= 2 else -1,
                    job_q,
                    res_q,
                    str(args.temp_dir),
                    str(args.output_dir),
                    args.epochs,
                    args.batch_size,
                    args.lr,
                    pretrained,
                ),
            )
            for gpu_idx in range(worker_count)
        ]
        for p in procs:
            p.start()
        for _ in range(len(jobs)):
            status, payload = res_q.get()
            if status != "ok":
                for p in procs:
                    p.terminate()
                raise RuntimeError(f"Worker failed:\n{payload}")
            all_results.append(payload)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"GPU worker exited with code {p.exitcode}")
    else:
        device = torch.device("cuda:0" if n_gpus == 1 else "cpu")
        arm_caches: Dict[str, Dict[str, Image.Image]] = {}
        for arm, bb, seed in jobs:
            if arm not in arm_caches:
                arm_caches[arm] = _load_arm_into_ram(args.temp_dir / arm)
            all_results.append(
                run_single_training_job(
                    arm=arm,
                    backbone=bb,
                    seed=seed,
                    image_cache=arm_caches[arm],
                    out_root=args.output_dir,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    device=device,
                    pretrained=pretrained,
                )
            )

    all_results.sort(key=lambda r: (str(r["arm"]), str(r["backbone"]), int(r["seed"])))
    summary_file = args.output_dir / "classification_checkpoints_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    elapsed_min = (time.time() - t_suite) / 60.0
    print(f"\nCompleted {len(all_results)} runs in {elapsed_min:.2f} minutes -> {summary_file}", flush=True)


if __name__ == "__main__":
    main()
