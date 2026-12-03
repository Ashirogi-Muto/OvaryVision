"""Security guards, upload validation, rate limiting, and sanitized log helpers."""

from __future__ import annotations

from collections import defaultdict, deque
import hashlib
import io
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import re
import threading
import time
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from ovaryvision.serving.config import ServingConfig

ALLOWED_IMAGE_FORMATS = {"PNG", "JPEG", "BMP", "TIFF"}
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def sanitize_log_text(value: object) -> str:
    """Strip CR/LF and non-printable control characters to prevent log forging."""
    cleaned = re.sub(r"[\r\n\x00-\x1f\x7f]", " ", str(value))
    return cleaned[:240]


def get_api_logger(logs_dir: Path) -> logging.Logger:
    """Create or return the rotated 10MB x 5 file logger for API inference telemetry."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("ovaryvision.api_inference")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    log_file = (logs_dir / "api_inference.log").resolve()
    has_handler = any(
        isinstance(h, RotatingFileHandler) and Path(h.baseFilename).resolve() == log_file
        for h in logger.handlers
    )
    if not has_handler:
        fmt = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        fh = RotatingFileHandler(log_file, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(sh)
    return logger


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Attach baseline HTTP security headers across all API responses."""

    async def dispatch(self, request: Request, call_next) -> Response:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        response.headers["Content-Security-Policy"] = "default-src 'none'; frame-ancestors 'none'"
        return response


class SlidingWindowRateLimiter:
    """Thread-safe per-client sliding-window rate limiter."""

    def __init__(self, max_requests: int, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, client_key: str) -> Tuple[bool, int]:
        if self.max_requests <= 0:
            return True, 0
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            q = self._hits[client_key]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (now - q[0])) + 1)
                return False, retry_after
            q.append(now)
            return True, 0


class UploadValidationError(ValueError):
    """Raised when an uploaded image fails security or format validation."""

    def __init__(self, message: str, code: str = "INVALID_UPLOAD") -> None:
        super().__init__(message)
        self.code = code


def validate_and_decode_image(
    raw_bytes: bytes,
    filename: Optional[str],
    cfg: ServingConfig,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Validate file size, extension, magic header, and decode EXIF-stripped RGB pixels."""
    if not raw_bytes:
        raise UploadValidationError("Uploaded file is empty.", code="EMPTY_FILE")

    if len(raw_bytes) > cfg.max_upload_bytes:
        raise UploadValidationError(
            f"Upload size ({len(raw_bytes)} bytes) exceeds limit ({cfg.max_upload_bytes} bytes).",
            code="FILE_TOO_LARGE",
        )

    safe_name = Path(filename or "upload.png").name
    ext = Path(safe_name).suffix.lower()
    if ext and ext not in ALLOWED_EXTENSIONS:
        raise UploadValidationError(
            f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
            code="UNSUPPORTED_EXTENSION",
        )

    # Reject text/XML/HTML/SVG payloads immediately before Pillow opens them
    head_sample = raw_bytes[:512].lstrip().lower()
    if head_sample.startswith((b"<svg", b"<?xml", b"<!doctype", b"<html", b"<script")):
        raise UploadValidationError("Active markup / SVG uploads are prohibited.", code="DISALLOWED_MARKUP")

    prev_max = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = cfg.max_image_pixels
    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            img_format = (probe.format or "").upper()
            if img_format not in ALLOWED_IMAGE_FORMATS:
                raise UploadValidationError(
                    f"Unsupported image format '{img_format or 'UNKNOWN'}'. Allowed: {sorted(ALLOWED_IMAGE_FORMATS)}",
                    code="UNSUPPORTED_FORMAT",
                )
            probe.verify()

        with Image.open(io.BytesIO(raw_bytes)) as full_img:
            width, height = full_img.size
            if width < 32 or height < 32:
                raise UploadValidationError(
                    f"Image dimensions ({width}x{height}) too small; minimum is 32x32.",
                    code="IMAGE_TOO_SMALL",
                )
            if width * height > cfg.max_image_pixels:
                raise UploadValidationError(
                    f"Pixel count ({width * height}) exceeds safety cap ({cfg.max_image_pixels}).",
                    code="IMAGE_TOO_LARGE",
                )
            # Apply EXIF orientation and extract pure pixel array (drops embedded EXIF/metadata)
            oriented = ImageOps.exif_transpose(full_img)
            rgb = oriented.convert("RGB")
            arr = np.array(rgb, dtype=np.uint8)
    except UploadValidationError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise UploadValidationError(f"Invalid or corrupted image file: {exc}", code="CORRUPT_IMAGE") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = prev_max

    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    meta: Dict[str, object] = {
        "sanitized_filename": sanitize_log_text(safe_name),
        "format": img_format,
        "width": int(arr.shape[1]),
        "height": int(arr.shape[0]),
        "channels": int(arr.shape[2]),
        "byte_size": len(raw_bytes),
        "sha256": sha256,
    }
    return arr, meta


def list_allowed_log_sources(cfg: ServingConfig) -> List[Dict[str, object]]:
    """Return strictly allow-listed readable log and summary files inside the project."""
    entries: List[Dict[str, object]] = []
    if cfg.logs_dir.is_dir():
        for p in sorted(cfg.logs_dir.iterdir()):
            if p.is_file() and (p.name.endswith(".log") or ".log." in p.name):
                stat = p.stat()
                entries.append({
                    "id": f"logs/{p.name}",
                    "name": p.name,
                    "category": "runtime_log",
                    "size_bytes": stat.st_size,
                    "modified_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(stat.st_mtime)),
                })

    kaggle_log = cfg.project_root / "outputs/benchmark_runs/kaggle/ovaryvision-benchmark.log"
    if kaggle_log.is_file():
        stat = kaggle_log.stat()
        entries.append({
            "id": "kaggle/ovaryvision-benchmark.log",
            "name": "ovaryvision-benchmark.log",
            "category": "training_log",
            "size_bytes": stat.st_size,
            "modified_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(stat.st_mtime)),
        })

    cls_colab_log = cfg.cls_checkpoints_dir / "cls_benchmark.log"
    if cls_colab_log.is_file():
        stat = cls_colab_log.stat()
        entries.append({
            "id": "classification/cls_benchmark.log",
            "name": "cls_benchmark.log",
            "category": "training_log",
            "size_bytes": stat.st_size,
            "modified_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(stat.st_mtime)),
        })

    return entries


def resolve_allowed_log_path(log_id: str, cfg: ServingConfig) -> Path:
    """Resolve an allow-listed log ID cleanly with path containment verification."""
    clean_id = log_id.strip()
    if clean_id == "kaggle/ovaryvision-benchmark.log":
        target = (cfg.project_root / "outputs/benchmark_runs/kaggle/ovaryvision-benchmark.log").resolve()
        root = (cfg.project_root / "outputs/benchmark_runs/kaggle").resolve()
    elif clean_id == "classification/cls_benchmark.log":
        target = (cfg.cls_checkpoints_dir / "cls_benchmark.log").resolve()
        root = cfg.cls_checkpoints_dir.resolve()
    elif clean_id.startswith("logs/"):
        filename = Path(clean_id).name
        if clean_id != f"logs/{filename}":
            raise ValueError("Invalid log path structure.")
        root = cfg.logs_dir.resolve()
        target = (root / filename).resolve()
    else:
        raise ValueError("Log source is not in the allow-list.")

    if not str(target).startswith(str(root) + "/") or not target.is_file():
        raise FileNotFoundError(f"Allowed log source not found: {sanitize_log_text(log_id)}")
    return target
