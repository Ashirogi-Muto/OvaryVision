"""Configuration management for the OvaryVision inference API server."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

from pydantic import BaseModel, Field, field_validator


def _default_project_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent.parent


class ServingConfig(BaseModel):
    """Typed runtime configuration loaded strictly from environment variables and defaults."""

    project_root: Path = Field(default_factory=_default_project_root)
    host: str = Field(default_factory=lambda: os.getenv("OVARYVISION_API_HOST", "127.0.0.1"))
    port: int = Field(default_factory=lambda: int(os.getenv("OVARYVISION_API_PORT", "8100")))
    allowed_origins: List[str] = Field(
        default_factory=lambda: [
            origin.strip()
            for origin in os.getenv(
                "OVARYVISION_ALLOWED_ORIGINS",
                "https://prototype.ashi.studio,http://prototype.ashi.studio,http://161.118.168.100:5174,http://127.0.0.1:5174,http://localhost:5174",
            ).split(",")
            if origin.strip()
        ]
    )
    max_upload_bytes: int = Field(
        default_factory=lambda: int(os.getenv("OVARYVISION_MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
    )
    max_image_pixels: int = Field(
        default_factory=lambda: int(os.getenv("OVARYVISION_MAX_IMAGE_PIXELS", str(4096 * 4096)))
    )
    inference_concurrency: int = Field(
        default_factory=lambda: int(os.getenv("OVARYVISION_INFERENCE_CONCURRENCY", "1"))
    )
    inference_timeout_seconds: float = Field(
        default_factory=lambda: float(os.getenv("OVARYVISION_INFERENCE_TIMEOUT_SEC", "90.0"))
    )
    rate_limit_rpm: int = Field(
        default_factory=lambda: int(os.getenv("OVARYVISION_RATE_LIMIT_RPM", "30"))
    )
    max_cached_models: int = Field(
        default_factory=lambda: int(os.getenv("OVARYVISION_MAX_CACHED_MODELS", "12"))
    )
    segmentation_resolution: int = 512
    classification_resolution: int = 256
    dilation_radius: int = 2

    @field_validator("host")
    @classmethod
    def validate_host(cls, v: str) -> str:
        # Security Domain 09: prevent silent wildcard exposure unless explicitly configured via env var.
        cleaned = v.strip()
        if cleaned == "0.0.0.0" and os.getenv("OVARYVISION_ALLOW_PUBLIC_BIND", "false").lower() != "true":
            raise ValueError(
                "Wildcard bind 0.0.0.0 blocked by default (set OVARYVISION_ALLOW_PUBLIC_BIND=true only if intended)."
            )
        return cleaned

    @property
    def logs_dir(self) -> Path:
        return self.project_root / "logs"

    @property
    def seg_checkpoints_dir(self) -> Path:
        return self.project_root / "outputs/benchmark_runs/segmentation_benchmark"

    @property
    def cls_checkpoints_dir(self) -> Path:
        return self.project_root / "outputs/benchmark_runs/classification_checkpoints"

    @property
    def cls_legacy_full_dir(self) -> Path:
        return self.project_root / "outputs/benchmark_runs/full_benchmark"

    @property
    def cls_kaggle_dir(self) -> Path:
        return self.project_root / "outputs/benchmark_runs/kaggle/output"

    @property
    def seg_split_manifest(self) -> Path:
        return self.project_root / "data/manifests/mmotu_2d_segmentation_split.csv"

    @property
    def seg_summary_json(self) -> Path:
        return self.seg_checkpoints_dir / "final_three_seed_benchmark/final_benchmark_summary.json"

    @property
    def cls_summary_json(self) -> Path:
        return self.cls_legacy_full_dir / "master_benchmark_summary.json"
