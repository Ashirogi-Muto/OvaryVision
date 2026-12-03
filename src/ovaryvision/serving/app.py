"""FastAPI server exposing OvaryVision inference, model registry, and benchmark logs."""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import asynccontextmanager
import csv
import json
from pathlib import Path
import time
from typing import Any, Deque, Dict, List, Literal, Optional
import uuid

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import numpy as np
from PIL import Image
from pydantic import BaseModel
import torch

from ovaryvision.serving.config import ServingConfig
from ovaryvision.serving.inference import run_three_arm_inference
from ovaryvision.serving.model_registry import ModelRegistry
from ovaryvision.serving.security import (
    SecurityHeadersMiddleware,
    SlidingWindowRateLimiter,
    UploadValidationError,
    get_api_logger,
    list_allowed_log_sources,
    resolve_allowed_log_path,
    sanitize_log_text,
    validate_and_decode_image,
)


class SlotActivationRequest(BaseModel):
    slot: str
    model_key: str


def _client_key(request: Request) -> str:
    direct = request.client.host if request.client else "unknown"
    if direct in ("127.0.0.1", "::1"):
        forwarded = request.headers.get("x-real-ip") or request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[0].strip()[:64]
    return direct


def _load_sample_index(cfg: ServingConfig) -> Dict[str, Dict[str, str]]:
    """Load the official 469 held-out test scan index from the segmentation split manifest."""
    samples: Dict[str, Dict[str, str]] = {}
    if not cfg.seg_split_manifest.is_file():
        return samples
    with open(cfg.seg_split_manifest, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("segmentation_split", "").strip() == "held_out_test":
                samples[str(row["image_id"])] = row
    return samples


def create_app(config: Optional[ServingConfig] = None) -> FastAPI:
    cfg = config or ServingConfig()
    logger = get_api_logger(cfg.logs_dir)
    registry = ModelRegistry(cfg)
    limiter = SlidingWindowRateLimiter(max_requests=cfg.rate_limit_rpm, window_seconds=60.0)
    infer_semaphore = asyncio.Semaphore(max(cfg.inference_concurrency, 1))
    inference_history: Deque[Dict[str, Any]] = deque(maxlen=50)
    sample_index = _load_sample_index(cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        counts = registry.refresh_inventory()
        logger.info(
            f"OvaryVision API startup | host={cfg.host} port={cfg.port} | "
            f"seg_checkpoints={counts['segmentation']} cls_checkpoints={counts['classification']} | "
            f"test_samples={len(sample_index)} | torch={torch.__version__}"
        )
        yield
        logger.info("OvaryVision API shutdown cleanly.")

    app = FastAPI(
        title="OvaryVision Local Model & Benchmark API",
        version="0.1.0",
        description="Local 3-arm ultrasound segmentation, classification calibration, and benchmark log telemetry.",
        lifespan=lifespan,
    )

    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        req_id = str(uuid.uuid4())
        logger.error(
            f"Unhandled exception [req_id={req_id}] route={sanitize_log_text(request.url.path)}: {exc}",
            exc_info=True,
        )
        return JSONResponse(
            status_code=500,
            content={
                "error": "Internal inference server error.",
                "code": "INTERNAL_SERVER_ERROR",
                "request_id": req_id,
            },
        )

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        models_list = registry.list_descriptors()
        return {
            "status": "ok",
            "timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "device": "cpu (ARM64)" if not torch.cuda.is_available() else "cuda",
            "torch_version": torch.__version__,
            "bind": f"{cfg.host}:{cfg.port}",
            "segmentation_models_available": sum(1 for m in models_list if m["task"] == "segmentation"),
            "classification_models_available": sum(1 for m in models_list if m["task"] == "classification"),
            "models_loaded_in_ram": sum(1 for m in models_list if m["loaded_in_ram"]),
            "max_cached_models": cfg.max_cached_models,
            "heldout_test_samples": len(sample_index),
        }

    @app.get("/api/models")
    def list_models(refresh: bool = Query(default=False)) -> Dict[str, Any]:
        if refresh:
            registry.refresh_inventory()
        descriptors = registry.list_descriptors()
        return {
            "count": len(descriptors),
            "active_slots": registry.get_active_slots(),
            "models": descriptors,
        }

    @app.post("/api/models/refresh")
    def refresh_models() -> Dict[str, Any]:
        counts = registry.refresh_inventory()
        logger.info(f"Model registry refreshed | seg={counts['segmentation']} cls={counts['classification']}")
        return {"status": "refreshed", "counts": counts, "active_slots": registry.get_active_slots()}

    @app.post("/api/models/activate")
    def activate_model_slot(payload: SlotActivationRequest) -> Dict[str, Any]:
        try:
            updated = registry.set_active_slot(payload.slot, payload.model_key, persist=True)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        logger.info(f"MODEL_SLOT_SWITCH slot={sanitize_log_text(payload.slot)} key={sanitize_log_text(payload.model_key)}")
        return {"status": "activated", "active_slots": updated}

    @app.post("/api/models/evict")
    def evict_model_cache() -> Dict[str, Any]:
        evicted = registry.evict_ram_cache()
        logger.info(f"RAM_CACHE_EVICTED count={evicted}")
        return {"status": "evicted", "evicted_count": evicted}

    async def _execute_inference(
        raw_arr: np.ndarray,
        image_meta: Dict[str, Any],
        seg_seed: str,
        include_classification: bool,
        cls_backbone: str,
        cls_seed: str,
        gt_mask: Optional[np.ndarray] = None,
        gt_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        try:
            async with infer_semaphore:
                result = await asyncio.wait_for(
                    asyncio.to_thread(
                        run_three_arm_inference,
                        raw_arr=raw_arr,
                        image_meta=image_meta,
                        registry=registry,
                        cfg=cfg,
                        seg_seed_mode=seg_seed,
                        include_classification=include_classification,
                        cls_backbone=cls_backbone,
                        cls_seed_mode=cls_seed,
                        gt_tumour_mask=gt_mask,
                        gt_metadata=gt_meta,
                    ),
                    timeout=cfg.inference_timeout_seconds,
                )
        except asyncio.TimeoutError as exc:
            raise HTTPException(
                status_code=504,
                detail=f"Inference timed out after {cfg.inference_timeout_seconds}s.",
            ) from exc

        compact_record = {
            "request_id": result["request_id"],
            "timestamp_utc": result["timestamp_utc"],
            "filename": result["input_metadata"]["sanitized_filename"],
            "dimensions": f"{result['input_metadata']['width']}x{result['input_metadata']['height']}",
            "seg_seed_mode": seg_seed,
            "cls_backbone": cls_backbone if include_classification else "disabled",
            "cls_seed_mode": cls_seed if include_classification else "disabled",
            "total_duration_ms": result["total_duration_ms"],
            "caliper_pixels": result["caliper_analysis"]["core_pixels"],
            "qc_status": result["caliper_analysis"]["qc_status"],
            "arm_a_area_pct": result["arms"]["arm_a_raw"]["predicted_area_pct"],
            "arm_b_area_pct": result["arms"]["arm_b_inpainted"]["predicted_area_pct"],
            "arm_c_area_pct": result["arms"]["arm_c_masked"]["predicted_area_pct"],
            "dsc_c_vs_b": result["inter_arm_comparison"]["c_vs_b"]["dsc"],
            "trace_count": len(result["trace_logs"]),
            "trace_logs": result["trace_logs"],
        }
        inference_history.appendleft(compact_record)
        logger.info(
            f"INFER_OK req={result['request_id']} file={result['input_metadata']['sanitized_filename']} "
            f"size={compact_record['dimensions']} seg_seed={seg_seed} "
            f"caliper_px={compact_record['caliper_pixels']} "
            f"areas=[A:{compact_record['arm_a_area_pct']}%,B:{compact_record['arm_b_area_pct']}%,C:{compact_record['arm_c_area_pct']}%] "
            f"dsc_CB={compact_record['dsc_c_vs_b']} elapsed={result['total_duration_ms']}ms"
        )
        return result

    @app.post("/api/infer")
    async def infer_upload(
        request: Request,
        file: UploadFile = File(...),
        seg_seed: Literal["active", "ensemble", "42", "1337", "2026"] = Form("active"),
        include_classification: bool = Form(True),
        cls_backbone: Literal["active", "convnext_small", "efficientnet_b3", "both"] = Form("convnext_small"),
        cls_seed: Literal["active", "ensemble", "42", "1337", "2026"] = Form("active"),
    ) -> Dict[str, Any]:
        allowed, retry_after = limiter.allow(_client_key(request))
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded. Retry in {retry_after}s.",
                headers={"Retry-After": str(retry_after)},
            )

        raw_bytes = await file.read(cfg.max_upload_bytes + 1)
        try:
            raw_arr, img_meta = validate_and_decode_image(raw_bytes, file.filename, cfg)
        except UploadValidationError as exc:
            logger.warning(f"UPLOAD_REJECTED code={exc.code} filename={sanitize_log_text(file.filename)}: {exc}")
            raise HTTPException(status_code=400, detail={"error": str(exc), "code": exc.code}) from exc

        return await _execute_inference(
            raw_arr=raw_arr,
            image_meta=img_meta,
            seg_seed=seg_seed,
            include_classification=include_classification,
            cls_backbone=cls_backbone,
            cls_seed=cls_seed,
        )

    @app.get("/api/sample-scans")
    def list_sample_scans(limit: int = Query(default=40, ge=1, le=200)) -> Dict[str, Any]:
        items: List[Dict[str, Any]] = []
        # Provide balanced mix of malignant, benign tumour, and normal ovary test scans
        ordered = sorted(
            sample_index.values(),
            key=lambda r: (
                0 if int(r["diagnostic_label"]) == 1 else (1 if r.get("fine_grained_class") == "NormalOvary" else 2),
                int(r["image_id"]) if r["image_id"].isdigit() else 999999,
            ),
        )
        for r in ordered[:limit]:
            items.append({
                "image_id": r["image_id"],
                "fine_grained_class": r.get("fine_grained_class", ""),
                "diagnostic_label": int(r["diagnostic_label"]),
                "is_normal": r.get("fine_grained_class") == "NormalOvary",
            })
        return {"total_test_scans": len(sample_index), "samples": items}

    @app.post("/api/infer-sample/{image_id}")
    async def infer_sample_scan(
        request: Request,
        image_id: str,
        seg_seed: Literal["active", "ensemble", "42", "1337", "2026"] = Query("active"),
        include_classification: bool = Query(True),
        cls_backbone: Literal["active", "convnext_small", "efficientnet_b3", "both"] = Query("convnext_small"),
        cls_seed: Literal["active", "ensemble", "42", "1337", "2026"] = Query("active"),
    ) -> Dict[str, Any]:
        allowed, retry_after = limiter.allow(_client_key(request))
        if not allowed:
            raise HTTPException(status_code=429, detail=f"Rate limit exceeded. Retry in {retry_after}s.")

        clean_id = image_id.strip()
        rec = sample_index.get(clean_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Held-out test sample '{sanitize_log_text(clean_id)}' not found.")

        img_path = (cfg.project_root / rec["relative_image_path"]).resolve()
        mask_path = (cfg.project_root / rec["tumor_mask_path"]).resolve()
        if not img_path.is_file():
            raise HTTPException(status_code=404, detail="Sample scan image file missing on disk.")

        raw_bytes = img_path.read_bytes()
        raw_arr, img_meta = validate_and_decode_image(raw_bytes, img_path.name, cfg)

        is_normal = rec.get("fine_grained_class") == "NormalOvary"
        gt_mask = None
        if mask_path.is_file():
            with Image.open(mask_path) as m_pil:
                orig_m = (np.array(m_pil.convert("L")) > 0).astype(np.uint8)
            gt_mask = np.zeros_like(orig_m, dtype=np.uint8) if is_normal else orig_m

        gt_meta = {
            "image_id": clean_id,
            "split_role": "held_out_test",
            "fine_grained_class": rec.get("fine_grained_class", ""),
            "diagnostic_label": int(rec["diagnostic_label"]),
            "is_normal_ovary": is_normal,
        }

        return await _execute_inference(
            raw_arr=raw_arr,
            image_meta=img_meta,
            seg_seed=seg_seed,
            include_classification=include_classification,
            cls_backbone=cls_backbone,
            cls_seed=cls_seed,
            gt_mask=gt_mask,
            gt_meta=gt_meta,
        )

    @app.get("/api/logs/files")
    def get_log_files() -> Dict[str, Any]:
        sources = list_allowed_log_sources(cfg)
        return {"count": len(sources), "files": sources}

    @app.get("/api/logs/content")
    def get_log_content(
        log_id: str = Query(..., description="Allow-listed log file identifier"),
        tail_lines: int = Query(default=250, ge=10, le=2000),
    ) -> Dict[str, Any]:
        try:
            path = resolve_allowed_log_path(log_id, cfg)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        text = path.read_text(encoding="utf-8", errors="replace")
        all_lines = text.splitlines()
        sliced = all_lines[-tail_lines:]
        return {
            "log_id": log_id,
            "total_lines": len(all_lines),
            "returned_lines": len(sliced),
            "size_bytes": path.stat().st_size,
            "lines": sliced,
        }

    @app.get("/api/logs/inference-history")
    def get_inference_history() -> Dict[str, Any]:
        return {
            "count": len(inference_history),
            "history": list(inference_history),
        }

    @app.get("/api/benchmark-summary")
    def get_benchmark_summary() -> Dict[str, Any]:
        seg_summary: Dict[str, Any] = {}
        cls_summary: List[Dict[str, Any]] = []
        if cfg.seg_summary_json.is_file():
            with open(cfg.seg_summary_json, "r", encoding="utf-8") as f:
                seg_summary = json.load(f)
        if cfg.cls_summary_json.is_file():
            with open(cfg.cls_summary_json, "r", encoding="utf-8") as f:
                cls_summary = json.load(f)

        new_cls_summary_file = cfg.cls_checkpoints_dir / "classification_checkpoints_summary.json"
        new_cls_summary: List[Dict[str, Any]] = []
        if new_cls_summary_file.is_file():
            with open(new_cls_summary_file, "r", encoding="utf-8") as f:
                new_cls_summary = json.load(f)

        return {
            "segmentation_benchmark": seg_summary,
            "classification_frozen_benchmark": cls_summary,
            "classification_hosted_checkpoints": new_cls_summary,
        }

    return app


app = create_app()
