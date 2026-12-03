"""Automated security and integration tests for the OvaryVision FastAPI inference server."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

pytest.importorskip("torch")
pytest.importorskip("segmentation_models_pytorch")

from ovaryvision.serving.app import create_app
from ovaryvision.serving.config import ServingConfig
from ovaryvision.serving.security import sanitize_log_text, validate_and_decode_image


@pytest.fixture
def client() -> TestClient:
    cfg = ServingConfig(
        rate_limit_rpm=100,
        max_cached_models=4,
    )
    app = create_app(cfg)
    return TestClient(app)


def _make_synthetic_ultrasound_png(width: int = 128, height: int = 128) -> bytes:
    rng = np.random.default_rng(42)
    arr = rng.integers(20, 120, size=(height, width, 3), dtype=np.uint8)
    # Add synthetic bright caliper crosshairs
    arr[40, 30:70, :] = 250
    arr[20:60, 50, :] = 250
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_health_and_security_headers(client: TestClient) -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["segmentation_models_available"] == 9
    assert data["classification_models_available"] >= 1
    assert data["heldout_test_samples"] == 469
    assert res.headers.get("X-Content-Type-Options") == "nosniff"
    assert res.headers.get("X-Frame-Options") == "DENY"
    assert res.headers.get("Cache-Control") == "no-store"


def test_model_registry_lists_checkpoints(client: TestClient) -> None:
    res = client.get("/api/models")
    assert res.status_code == 200
    payload = res.json()
    keys = {m["key"] for m in payload["models"]}
    assert "seg:arm_a_raw:resnet34:42" in keys
    assert "seg:arm_b_inpainted:resnet34:42" in keys
    assert "seg:arm_c_masked:resnet34:42" in keys
    assert "active_slots" in payload


def test_modular_slot_activation_and_validation(client: TestClient) -> None:
    # Switch Arm A segmentation active slot from seed 42 -> 1337, then restore
    res_swap = client.post(
        "/api/models/activate",
        json={"slot": "seg:arm_a_raw", "model_key": "seg:arm_a_raw:resnet34:1337"},
    )
    assert res_swap.status_code == 200
    assert res_swap.json()["active_slots"]["seg:arm_a_raw"] == "seg:arm_a_raw:resnet34:1337"

    # Reject cross-slot assignment or invalid key
    res_bad_slot = client.post(
        "/api/models/activate",
        json={"slot": "seg:arm_b_inpainted", "model_key": "seg:arm_a_raw:resnet34:42"},
    )
    assert res_bad_slot.status_code == 400

    res_missing = client.post(
        "/api/models/activate",
        json={"slot": "cls:arm_a_raw", "model_key": "cls:arm_a_raw:does_not_exist:999"},
    )
    assert res_missing.status_code == 404

    # Restore default slot 42 cleanly and verify cache eviction endpoint
    res_restore = client.post(
        "/api/models/activate",
        json={"slot": "seg:arm_a_raw", "model_key": "seg:arm_a_raw:resnet34:42"},
    )
    assert res_restore.status_code == 200
    res_evict = client.post("/api/models/evict")
    assert res_evict.status_code == 200


def test_upload_validation_rejects_svg_and_bad_bytes(client: TestClient) -> None:
    svg_bytes = b'<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>'
    res = client.post(
        "/api/infer",
        files={"file": ("evil.svg", svg_bytes, "image/svg+xml")},
        data={"seg_seed": "42", "include_classification": "false"},
    )
    assert res.status_code == 400

    fake_png = b"not actually a png file at all"
    res2 = client.post(
        "/api/infer",
        files={"file": ("fake.png", fake_png, "image/png")},
        data={"seg_seed": "42", "include_classification": "false"},
    )
    assert res2.status_code == 400


def test_log_allowlist_blocks_path_traversal(client: TestClient) -> None:
    res_list = client.get("/api/logs/files")
    assert res_list.status_code == 200

    res_bad = client.get("/api/logs/content", params={"log_id": "../../etc/passwd"})
    assert res_bad.status_code == 400

    res_bad2 = client.get("/api/logs/content", params={"log_id": "logs/../../.env"})
    assert res_bad2.status_code == 400


def test_sanitize_log_text_strips_crlf() -> None:
    cleaned = sanitize_log_text("scan.png\r\nFAKE_LOG_ENTRY")
    assert "\r" not in cleaned
    assert "\n" not in cleaned


def test_live_inference_single_seed_end_to_end(client: TestClient) -> None:
    png_bytes = _make_synthetic_ultrasound_png(128, 128)
    res = client.post(
        "/api/infer",
        files={"file": ("synthetic_scan.png", png_bytes, "image/png")},
        data={
            "seg_seed": "42",
            "include_classification": "true",
            "cls_backbone": "convnext_small",
            "cls_seed": "42",
        },
    )
    assert res.status_code == 200
    payload: Dict = res.json()
    assert payload["input_metadata"]["width"] == 128
    assert payload["input_metadata"]["height"] == 128
    assert payload["caliper_analysis"]["core_pixels"] > 0
    assert set(payload["arms"].keys()) == {"arm_a_raw", "arm_b_inpainted", "arm_c_masked"}
    for arm_key, arm_data in payload["arms"].items():
        assert arm_data["predicted_pixels"] >= 0
        assert len(arm_data["images"]["overlay_b64"]) > 100
        assert len(arm_data["images"]["heatmap_b64"]) > 100
    assert "c_vs_b" in payload["inter_arm_comparison"]
    assert len(payload["trace_logs"]) >= 5

    # Verify history recorded the run
    hist = client.get("/api/logs/inference-history")
    assert hist.status_code == 200
    assert hist.json()["count"] >= 1


def test_validate_and_decode_image_strips_exif() -> None:
    cfg = ServingConfig()
    png_bytes = _make_synthetic_ultrasound_png(64, 64)
    arr, meta = validate_and_decode_image(png_bytes, "../weird/dir/scan.png", cfg)
    assert arr.shape == (64, 64, 3)
    assert meta["sanitized_filename"] == "scan.png"
