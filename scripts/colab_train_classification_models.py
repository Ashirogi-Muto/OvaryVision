#!/usr/bin/env python3
"""Colab G4 Full-Cohort 18-Run Classification Benchmark Trainer (with .pth Checkpoints).

Trains all 18 models of the OvaryVision 3x2x3 classification benchmark:
- 3 Preprocessing Arms: arm_a_raw, arm_b_inpainted (Telea + 2px dilation), arm_c_masked (c=0 + 2px dilation)
- 2 Backbones: convnext_small, efficientnet_b3
- 3 Random Seeds: 42, 1337, 2026

Saves weights-only-safe state_dict (`best_model.pth`), validation-calibrated `metrics.json`,
per-scan `predictions.csv`, and per-arm gzipped tar archives ready for local VPS deployment.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ovaryvision.annotation_workflow import extract_caliper_candidate_mask
from ovaryvision.calibration import (
    apply_temperature_scaling,
    compute_brier_score,
    compute_calibration_bins,
    fit_temperature_scaling,
)
from ovaryvision.preprocessing import OpenCVInpainter, apply_arm_a, apply_arm_b, apply_arm_c

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from torchvision import models, transforms

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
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


class ClassificationDataset(Dataset):
    def __init__(
        self,
        records: List[Dict[str, str]],
        arm_dir: Path,
        transform: transforms.Compose,
    ) -> None:
        self.records = records
        self.arm_dir = arm_dir
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        rec = self.records[idx]
        image_id = str(rec["image_id"])
        img_path = self.arm_dir / f"{image_id}.png"
        if not img_path.is_file():
            candidates = list(self.arm_dir.glob(f"{image_id}.*"))
            if not candidates:
                raise FileNotFoundError(f"Missing image {image_id} in {self.arm_dir}")
            img_path = candidates[0]

        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            tensor = self.transform(rgb)
        label = int(rec["diagnostic_label"])
        return tensor, label, image_id


def build_backbone(backbone: str, num_classes: int = 2) -> nn.Module:
    name = backbone.lower().strip()
    if name == "convnext_small":
        m = models.convnext_small(weights=models.ConvNeXt_Small_Weights.DEFAULT)
        in_f = m.classifier[2].in_features
        m.classifier[2] = nn.Linear(in_f, num_classes)
        return m
    if name == "efficientnet_b3":
        m = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.DEFAULT)
        in_f = m.classifier[1].in_features
        m.classifier[1] = nn.Linear(in_f, num_classes)
        return m
    raise ValueError(f"Unsupported backbone: {backbone}")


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


def prepare_arm_images(raw_dir: Path, prep_root: Path) -> None:
    """Preprocess all 1,469 MMOTU images into Arm A, Arm B (Telea), and Arm C (Zero-Mask)."""
    arm_a_dir = prep_root / "arm_a_raw"
    arm_b_dir = prep_root / "arm_b_inpainted"
    arm_c_dir = prep_root / "arm_c_masked"
    for d in (arm_a_dir, arm_b_dir, arm_c_dir):
        d.mkdir(parents=True, exist_ok=True)

    raw_files = sorted(list(raw_dir.glob("*.JPG")) + list(raw_dir.glob("*.jpg")) + list(raw_dir.glob("*.png")))
    print(f"Preparing Arms A/B/C for {len(raw_files)} scans in {prep_root}...", flush=True)
    inpainter = OpenCVInpainter(method="telea", inpaint_radius=3)
    t0 = time.time()
    caliper_hits = 0

    for idx, p in enumerate(raw_files, 1):
        stem = p.stem
        out_a = arm_a_dir / f"{stem}.png"
        out_b = arm_b_dir / f"{stem}.png"
        out_c = arm_c_dir / f"{stem}.png"
        if out_a.is_file() and out_b.is_file() and out_c.is_file():
            continue

        with Image.open(p) as pil_img:
            arr = np.array(pil_img.convert("RGB"))

        mask, _ = extract_caliper_candidate_mask(arr)
        if np.any(mask):
            caliper_hits += 1

        img_a = apply_arm_a(arr)
        img_b = apply_arm_b(arr, mask, inpainter=inpainter, dilation_radius=2)
        img_c = apply_arm_c(arr, mask, fill_value=0, dilation_radius=2)

        Image.fromarray(img_a).save(out_a)
        Image.fromarray(img_b).save(out_b)
        Image.fromarray(img_c).save(out_c)

        if idx % 300 == 0 or idx == len(raw_files):
            print(f"  Preprocessed {idx}/{len(raw_files)} scans ({time.time() - t0:.1f}s)...", flush=True)

    print(f"Preprocessing complete in {time.time() - t0:.1f}s (calipers detected in {caliper_hits} new scans).", flush=True)


def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    model.eval()
    logits_list: List[np.ndarray] = []
    labels_list: List[int] = []
    ids_list: List[str] = []
    with torch.no_grad():
        for images, labels, ids in loader:
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = model(images)
            logits_list.append(out.float().cpu().numpy())
            labels_list.extend(labels.numpy().tolist())
            ids_list.extend(ids)
    raw_logits = np.concatenate(logits_list, axis=0)
    bin_logits = raw_logits[:, 1] - raw_logits[:, 0]
    return bin_logits, raw_logits, np.array(labels_list, dtype=int), ids_list


def train_single_run(
    arm: str,
    backbone: str,
    seed: int,
    manifest_dir: Path,
    prep_root: Path,
    out_root: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> Dict[str, object]:
    set_seed(seed)
    run_name = f"{arm}_{backbone}_seed{seed}"
    run_dir = out_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "best_model.pth"
    metrics_path = run_dir / "metrics.json"

    if ckpt_path.is_file() and metrics_path.is_file():
        print(f"Skipping completed run: {run_name}", flush=True)
        with open(metrics_path, "r", encoding="utf-8") as f:
            return json.load(f)

    manifest_path = manifest_dir / f"mmotu_split_seed{seed}.csv"
    train_recs, val_recs, test_recs = [], [], []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            role = row["split_role"].lower().strip()
            if role == "train":
                train_recs.append(row)
            elif role == "val":
                val_recs.append(row)
            elif role in ("test_internal", "test", "test_external"):
                test_recs.append(row)

    arm_dir = prep_root / arm
    train_tf = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_loader = DataLoader(
        ClassificationDataset(train_recs, arm_dir, train_tf),
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )
    val_loader = DataLoader(
        ClassificationDataset(val_recs, arm_dir, eval_tf),
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )
    test_loader = DataLoader(
        ClassificationDataset(test_recs, arm_dir, eval_tf),
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    train_labels = [int(r["diagnostic_label"]) for r in train_recs]
    n_train = len(train_labels)
    n_pos = sum(train_labels)
    n_neg = n_train - n_pos
    alpha = torch.tensor([n_train / (2.0 * max(n_neg, 1)), n_train / (2.0 * max(n_pos, 1))], dtype=torch.float32).to(device)

    model = build_backbone(backbone, num_classes=2).to(device)
    criterion = FocalLoss(alpha=alpha, gamma=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_auc = -1.0
    best_epoch = 0
    patience_counter = 0
    t0 = time.time()

    print(f"----------------------------------------------------------------------", flush=True)
    print(f"BENCHMARK RUN: {run_name}", flush=True)
    print(f"----------------------------------------------------------------------", flush=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels, _ in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item()) * len(labels)

        scheduler.step()
        train_loss = running_loss / max(len(train_recs), 1)
        val_bin_logits, _, val_y, _ = evaluate_loader(model, val_loader, device)
        val_probs = 1.0 / (1.0 + np.exp(-val_bin_logits))
        val_auc = compute_roc_auc_numpy(val_probs, val_y)

        if epoch == 1 or epoch % 5 == 0 or val_auc > best_val_auc:
            print(f"  Epoch {epoch:02d}/{epochs:02d} | Loss: {train_loss:.4f} | Val AUROC: {val_auc:.4f}", flush=True)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch
            patience_counter = 0
            # Save pure tensor state_dict (weights_only=True compatible)
            cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(cpu_state, ckpt_path)
        else:
            patience_counter += 1
            if patience_counter >= 10:
                print(f"  Early stopping at epoch {epoch} (best ep={best_epoch}, Val AUROC={best_val_auc:.4f})", flush=True)
                break

    train_time = time.time() - t0
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state)

    val_bin_logits, _, val_y, _ = evaluate_loader(model, val_loader, device)
    optimal_t = fit_temperature_scaling(val_bin_logits, val_y)

    test_bin_logits, test_raw_logits, test_y, test_ids = evaluate_loader(model, test_loader, device)
    uncal_probs = 1.0 / (1.0 + np.exp(-test_bin_logits))
    cal_probs = apply_temperature_scaling(test_bin_logits, optimal_t)
    test_auc = compute_roc_auc_numpy(cal_probs, test_y)
    test_brier = compute_brier_score(cal_probs, test_y)
    cal_ece, _, _ = compute_calibration_bins(cal_probs, test_y, num_bins=10, strategy="uniform")
    uncal_ece, _, _ = compute_calibration_bins(uncal_probs, test_y, num_bins=10, strategy="uniform")
    preds = (cal_probs >= 0.5).astype(int)

    with open(run_dir / "predictions.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "image_id", "true_label", "raw_logit_0", "raw_logit_1", "binary_logit",
            "uncalibrated_prob", "calibrated_prob", "predicted_class", "arm", "backbone", "seed"
        ])
        for img_id, yt, (l0, l1), bl, pu, pc, pr in zip(
            test_ids, test_y, test_raw_logits, test_bin_logits, uncal_probs, cal_probs, preds
        ):
            w.writerow([img_id, int(yt), f"{l0:.5f}", f"{l1:.5f}", f"{bl:.5f}", f"{pu:.5f}", f"{pc:.5f}", int(pr), arm, backbone, seed])

    summary = {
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
        "weights_only_safe": True,
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"  [Result] Time: {train_time:.1f}s | Best Ep: {best_epoch} | T*: {optimal_t:.3f} | "
        f"Test AUROC: {test_auc:.4f} | ECE: {cal_ece:.4f} | Brier: {test_brier:.4f}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train all 18 OvaryVision classification models on GPU.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/mmotu/images"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--prep-root", type=Path, default=Path("/content/preprocessed_arms"))
    parser.add_argument("--output-dir", type=Path, default=Path("/content/classification_checkpoints"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required to run classification training.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 70, flush=True)
    print("OVARYVISION: 18-RUN CLASSIFICATION CHECKPOINT TRAINING ON GPU", flush=True)
    if device.type == "cuda":
        print(f"Compute Device: {device} ({torch.cuda.get_device_name(0)})", flush=True)
    else:
        print("Compute Device: cpu", flush=True)
    print("=" * 70, flush=True)

    prepare_arm_images(args.raw_dir, args.prep_root)

    arms = ["arm_a_raw", "arm_b_inpainted", "arm_c_masked"]
    backbones = ["convnext_small", "efficientnet_b3"]
    seeds = [42, 1337, 2026]

    all_results: List[Dict[str, object]] = []
    suite_start = time.time()
    run_idx = 0
    total_runs = len(arms) * len(backbones) * len(seeds)

    for arm in arms:
        for backbone in backbones:
            for seed in seeds:
                run_idx += 1
                print(f"\n>>> Progression: [{run_idx}/{total_runs}] (Elapsed: {(time.time() - suite_start)/60.0:.1f}m) <<<", flush=True)
                res = train_single_run(
                    arm=arm,
                    backbone=backbone,
                    seed=seed,
                    manifest_dir=args.manifest_dir,
                    prep_root=args.prep_root,
                    out_root=args.output_dir,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    device=device,
                )
                all_results.append(res)

    with open(args.output_dir / "classification_checkpoints_summary.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nAll {total_runs} runs finished in {(time.time() - suite_start)/60.0:.2f} minutes!", flush=True)

    # Package per-arm archives so each download stays well within Colab size limits
    for arm in arms:
        arm_dirs = [d.name for d in sorted(args.output_dir.iterdir()) if d.is_dir() and d.name.startswith(arm)]
        archive_path = args.output_dir.parent / f"cls_{arm}.tar.gz"
        subprocess.run(
            ["tar", "-czf", str(archive_path), "-C", str(args.output_dir), *arm_dirs],
            check=True,
        )
        size_mb = archive_path.stat().st_size / (1024 ** 2)
        print(f"Packaged {archive_path} ({size_mb:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
