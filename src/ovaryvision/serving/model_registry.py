"""Modular checkpoint discovery, pluggable model builders, slot switching, and LRU CPU cache."""

from __future__ import annotations

from collections import OrderedDict
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from torchvision import models

from ovaryvision.serving.config import ServingConfig

ARMS = ("arm_a_raw", "arm_b_inpainted", "arm_c_masked")
SEEDS = (42, 1337, 2026)
CLS_BACKBONES = ("convnext_small", "efficientnet_b3", "convnext_tiny", "efficientnet_b0")


def _build_smp_unet(architecture: str) -> nn.Module:
    return smp.Unet(
        encoder_name=architecture,
        encoder_weights=None,
        in_channels=3,
        classes=1,
    )


def _build_convnext_small(num_classes: int = 2) -> nn.Module:
    m = models.convnext_small(weights=None)
    m.classifier[2] = nn.Linear(m.classifier[2].in_features, num_classes)
    return m


def _build_convnext_tiny(num_classes: int = 2) -> nn.Module:
    m = models.convnext_tiny(weights=None)
    m.classifier[2] = nn.Linear(m.classifier[2].in_features, num_classes)
    return m


def _build_efficientnet_b3(num_classes: int = 2) -> nn.Module:
    m = models.efficientnet_b3(weights=None)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    return m


def _build_efficientnet_b0(num_classes: int = 2) -> nn.Module:
    m = models.efficientnet_b0(weights=None)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    return m


SEGMENTATION_BUILDERS: Dict[str, Callable[[], nn.Module]] = {
    "resnet34": lambda: _build_smp_unet("resnet34"),
    "resnet50": lambda: _build_smp_unet("resnet50"),
    "convnext_tiny": lambda: _build_smp_unet("tu-convnext_tiny"),
}

CLASSIFICATION_BUILDERS: Dict[str, Callable[[], nn.Module]] = {
    "convnext_small": lambda: _build_convnext_small(2),
    "convnext_tiny": lambda: _build_convnext_tiny(2),
    "efficientnet_b3": lambda: _build_efficientnet_b3(2),
    "efficientnet_b0": lambda: _build_efficientnet_b0(2),
}


class ModelDescriptor:
    """Metadata describing an on-disk trained model checkpoint."""

    def __init__(
        self,
        key: str,
        task: str,
        arm: str,
        backbone: str,
        seed: int,
        checkpoint_path: Path,
        metrics: Optional[Dict[str, Any]] = None,
        source: str = "local",
    ) -> None:
        self.key = key
        self.task = task
        self.arm = arm
        self.backbone = backbone
        self.seed = seed
        self.checkpoint_path = checkpoint_path
        self.metrics = metrics or {}
        self.source = source

    def to_dict(self, loaded: bool, is_active: bool = False) -> Dict[str, Any]:
        return {
            "key": self.key,
            "task": self.task,
            "arm": self.arm,
            "backbone": self.backbone,
            "seed": self.seed,
            "checkpoint_relpath": str(self.checkpoint_path.name),
            "size_mb": round(self.checkpoint_path.stat().st_size / (1024 * 1024), 2)
            if self.checkpoint_path.is_file()
            else 0.0,
            "metrics": self.metrics,
            "source": self.source,
            "loaded_in_ram": loaded,
            "is_active_slot": is_active,
        }


class ModelRegistry:
    """Thread-safe pluggable checkpoint scanner, active-slot manager, and LRU CPU cache."""

    def __init__(self, cfg: ServingConfig) -> None:
        self.cfg = cfg
        self.device = torch.device("cpu")
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, nn.Module] = OrderedDict()
        self._descriptors: Dict[str, ModelDescriptor] = {}
        self._active_slots: Dict[str, str] = {}
        self.refresh_inventory()

    @property
    def registry_manifest_path(self) -> Path:
        return self.cfg.project_root / "configs/serving_models.json"

    def _load_manifest_config(self) -> Tuple[Dict[str, str], List[Dict[str, Any]]]:
        default_slots = {
            f"{task}:{arm}": "auto"
            for task in ("seg", "cls")
            for arm in ARMS
        }
        if not self.registry_manifest_path.is_file():
            return default_slots, []
        with open(self.registry_manifest_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        slots = {**default_slots, **raw.get("active_slots", {})}
        custom = raw.get("custom_models", [])
        return slots, custom

    def _persist_active_slots(self, slots: Dict[str, str]) -> None:
        custom: List[Dict[str, Any]] = []
        if self.registry_manifest_path.is_file():
            with open(self.registry_manifest_path, "r", encoding="utf-8") as f:
                custom = json.load(f).get("custom_models", [])
        self.registry_manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.registry_manifest_path, "w", encoding="utf-8") as f:
            json.dump({"active_slots": slots, "custom_models": custom}, f, indent=2)

    def refresh_inventory(self) -> Dict[str, int]:
        """Rescan disk and declarative manifest for segmentation & classification checkpoints."""
        discovered: Dict[str, ModelDescriptor] = {}
        slots, custom_models = self._load_manifest_config()

        # 1. Auto-discover segmentation runs (arm_{a,b,c}_*_seed{42,1337,2026})
        for arm in ARMS:
            for seed in SEEDS:
                run_dir = self.cfg.seg_checkpoints_dir / f"{arm}_seed{seed}"
                ckpt = run_dir / "best_checkpoint.pth"
                if ckpt.is_file():
                    summary_file = run_dir / "run_summary.json"
                    metrics = {}
                    if summary_file.is_file():
                        with open(summary_file, "r", encoding="utf-8") as f:
                            metrics = json.load(f)
                    arch = str(metrics.get("architecture", "resnet34"))
                    key = f"seg:{arm}:{arch}:{seed}"
                    discovered[key] = ModelDescriptor(
                        key=key,
                        task="segmentation",
                        arm=arm,
                        backbone=arch,
                        seed=seed,
                        checkpoint_path=ckpt,
                        metrics=metrics,
                        source="segmentation_benchmark",
                    )

        # 2. Auto-discover Colab/Kaggle synced classification runs under classification_checkpoints/
        if self.cfg.cls_checkpoints_dir.is_dir():
            for run_dir in sorted(self.cfg.cls_checkpoints_dir.iterdir()):
                if not run_dir.is_dir():
                    continue
                ckpt = run_dir / "best_model.pth"
                if not ckpt.is_file():
                    continue
                metrics_file = run_dir / "metrics.json"
                metrics = {}
                if metrics_file.is_file():
                    with open(metrics_file, "r", encoding="utf-8") as f:
                        metrics = json.load(f)
                arm = str(metrics.get("arm", ""))
                backbone = str(metrics.get("backbone", ""))
                seed = int(metrics.get("seed", 42))
                if arm not in ARMS or backbone not in CLASSIFICATION_BUILDERS:
                    # Try parsing directory name <arm>_<backbone>_seed<seed>
                    for candidate_arm in ARMS:
                        if run_dir.name.startswith(candidate_arm + "_"):
                            arm = candidate_arm
                            rest = run_dir.name[len(candidate_arm) + 1 :]
                            if "_seed" in rest:
                                backbone, seed_str = rest.rsplit("_seed", 1)
                                seed = int(seed_str)
                            break
                if arm in ARMS and backbone in CLASSIFICATION_BUILDERS:
                    key = f"cls:{arm}:{backbone}:{seed}"
                    discovered[key] = ModelDescriptor(
                        key=key,
                        task="classification",
                        arm=arm,
                        backbone=backbone,
                        seed=seed,
                        checkpoint_path=ckpt,
                        metrics=metrics,
                        source="classification_checkpoints",
                    )

        # 3. Fallback: Kaggle Arm A ConvNeXt-Small Seed 42 checkpoint if not overridden
        fallback_key = "cls:arm_a_raw:convnext_small:42"
        if fallback_key not in discovered:
            k_dir = self.cfg.cls_kaggle_dir / "arm_a_convnext_small_seed42"
            k_ckpt = k_dir / "best_model.pth"
            if k_ckpt.is_file():
                k_metrics_file = k_dir / "metrics.json"
                metrics = {}
                if k_metrics_file.is_file():
                    with open(k_metrics_file, "r", encoding="utf-8") as f:
                        metrics = json.load(f)
                discovered[fallback_key] = ModelDescriptor(
                    key=fallback_key,
                    task="classification",
                    arm="arm_a_raw",
                    backbone="convnext_small",
                    seed=42,
                    checkpoint_path=k_ckpt,
                    metrics=metrics,
                    source="kaggle_baseline_fallback",
                )

        # 4. Register explicit custom_models from configs/serving_models.json (bounded inside outputs/)
        outputs_root = (self.cfg.project_root / "outputs").resolve()
        for entry in custom_models:
            rel = str(entry.get("checkpoint_path", "")).strip()
            if not rel:
                continue
            resolved = (self.cfg.project_root / rel).resolve()
            if not str(resolved).startswith(str(outputs_root) + "/") or not resolved.is_file():
                continue
            task = str(entry.get("task", "classification"))
            arm = str(entry.get("arm", "arm_a_raw"))
            backbone = str(entry.get("backbone", "convnext_small"))
            seed = int(entry.get("seed", 42))
            key = str(entry.get("key", f"{'seg' if task == 'segmentation' else 'cls'}:{arm}:{backbone}:{seed}"))
            discovered[key] = ModelDescriptor(
                key=key,
                task=task,
                arm=arm,
                backbone=backbone,
                seed=seed,
                checkpoint_path=resolved,
                metrics=entry.get("metrics", {}),
                source="custom_manifest",
            )

        with self._lock:
            self._descriptors = discovered
            self._active_slots = slots

        return {
            "segmentation": sum(1 for d in discovered.values() if d.task == "segmentation"),
            "classification": sum(1 for d in discovered.values() if d.task == "classification"),
        }

    def get_active_slots(self) -> Dict[str, str]:
        with self._lock:
            return dict(self._active_slots)

    def set_active_slot(self, slot_name: str, model_key: str, persist: bool = True) -> Dict[str, str]:
        """Switch the active model key for a task/arm slot cleanly without restart."""
        valid_slots = {f"{t}:{a}" for t in ("seg", "cls") for a in ARMS}
        if slot_name not in valid_slots:
            raise ValueError(f"Invalid slot '{slot_name}'. Expected one of {sorted(valid_slots)}")

        expected_prefix = slot_name + ":"
        if model_key != "auto":
            with self._lock:
                desc = self._descriptors.get(model_key)
            if desc is None:
                raise KeyError(f"Checkpoint '{model_key}' not found in registry.")
            if not model_key.startswith(expected_prefix):
                raise ValueError(f"Model '{model_key}' does not belong to slot '{slot_name}'.")

        with self._lock:
            self._active_slots[slot_name] = model_key
            updated = dict(self._active_slots)

        if persist:
            self._persist_active_slots(updated)
        return updated

    def evict_ram_cache(self) -> int:
        """Unload cached PyTorch models from RAM cleanly (next request reloads from disk)."""
        with self._lock:
            count = len(self._cache)
            self._cache.clear()
        return count

    def list_descriptors(self) -> List[Dict[str, Any]]:
        with self._lock:
            active_values = set(self._active_slots.values())
            return [
                desc.to_dict(loaded=(key in self._cache), is_active=(key in active_values))
                for key, desc in sorted(self._descriptors.items())
            ]

    def get_descriptor(self, key: str) -> Optional[ModelDescriptor]:
        with self._lock:
            return self._descriptors.get(key)

    def resolve_segmentation_models(self, arm: str, seed_mode: str) -> List[ModelDescriptor]:
        """Resolve either explicit active slot, specific seed, or multi-seed ensemble."""
        with self._lock:
            if seed_mode == "active":
                slot_key = self._active_slots.get(f"seg:{arm}", "auto")
                if slot_key != "auto" and slot_key in self._descriptors:
                    return [self._descriptors[slot_key]]
                seed_mode_eff = "42"
            else:
                seed_mode_eff = seed_mode

            target_seeds = SEEDS if seed_mode_eff == "ensemble" else (int(seed_mode_eff),)
            out: List[ModelDescriptor] = []
            for d in self._descriptors.values():
                if d.task == "segmentation" and d.arm == arm and d.seed in target_seeds:
                    out.append(d)
            out.sort(key=lambda d: d.seed)
            return out

    def available_classification_models(self, arm: str, backbone: str, seed_mode: str) -> List[ModelDescriptor]:
        with self._lock:
            if seed_mode == "active":
                slot_key = self._active_slots.get(f"cls:{arm}", "auto")
                if slot_key != "auto" and slot_key in self._descriptors:
                    d = self._descriptors[slot_key]
                    if backbone in ("both", "active", d.backbone):
                        return [d]
                return []

            target_seeds = SEEDS if seed_mode == "ensemble" else (int(seed_mode),)
            out: List[ModelDescriptor] = []
            for s in target_seeds:
                d = self._descriptors.get(f"cls:{arm}:{backbone}:{s}")
                if d is not None:
                    out.append(d)
            return out

    def get_or_load(self, key: str) -> Tuple[nn.Module, ModelDescriptor, bool, float]:
        """Return `(model, descriptor, cache_hit, load_ms)` using bounded LRU caching."""
        t0 = time.perf_counter()
        with self._lock:
            desc = self._descriptors.get(key)
            if desc is None:
                raise KeyError(f"Model checkpoint not available for key '{key}'")
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key], desc, True, (time.perf_counter() - t0) * 1000.0

            if desc.task == "segmentation":
                builder = SEGMENTATION_BUILDERS.get(desc.backbone)
                if builder is None:
                    raise ValueError(f"No segmentation builder registered for backbone '{desc.backbone}'")
                model = builder()
                ckpt = torch.load(desc.checkpoint_path, map_location=self.device, weights_only=True)
                state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
                model.load_state_dict(state_dict)
            elif desc.task == "classification":
                builder = CLASSIFICATION_BUILDERS.get(desc.backbone)
                if builder is None:
                    raise ValueError(f"No classification builder registered for backbone '{desc.backbone}'")
                model = builder()
                ckpt = torch.load(desc.checkpoint_path, map_location=self.device, weights_only=True)
                state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
                model.load_state_dict(state_dict)
            else:
                raise ValueError(f"Unknown model task: {desc.task}")

            model.to(self.device)
            model.eval()

            self._cache[key] = model
            self._cache.move_to_end(key)
            while len(self._cache) > max(self.cfg.max_cached_models, 1):
                self._cache.popitem(last=False)

            return model, desc, False, (time.perf_counter() - t0) * 1000.0
