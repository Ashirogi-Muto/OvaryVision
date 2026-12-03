"""Deterministic CPU inference pipeline for 3-arm ultrasound segmentation and classification."""

from __future__ import annotations

import base64
import io
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion
import torch

from ovaryvision.annotation_workflow import evaluate_artifact_qc, extract_caliper_candidate_mask
from ovaryvision.preprocessing import (
    OpenCVInpainter,
    apply_arm_a,
    apply_arm_b,
    apply_arm_c,
    dilate_binary_mask,
)
from ovaryvision.serving.config import ServingConfig
from ovaryvision.serving.model_registry import ARMS, CLS_BACKBONES, SEEDS, ModelRegistry

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

ARM_LABELS = {
    "arm_a_raw": "Arm A (Raw Baseline)",
    "arm_b_inpainted": "Arm B (Harmonic Inpainted)",
    "arm_c_masked": "Arm C (Zero-Masked)",
}


def _encode_png_b64(rgb_arr: np.ndarray, max_dim: int = 640) -> str:
    pil = Image.fromarray(rgb_arr.astype(np.uint8), mode="RGB")
    w, h = pil.size
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        pil = pil.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.BILINEAR)
    buf = io.BytesIO()
    pil.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _render_caliper_overlay(raw_arr: np.ndarray, caliper_mask: np.ndarray, dilated_mask: np.ndarray) -> np.ndarray:
    out = raw_arr.astype(np.float32).copy()
    band = (dilated_mask > 0) & (caliper_mask == 0)
    core = caliper_mask > 0
    # Amber halo for 2px dilation band, bright yellow for detected caliper core
    out[band] = 0.45 * out[band] + 0.55 * np.array([245.0, 158.0, 11.0], dtype=np.float32)
    out[core] = 0.25 * out[core] + 0.75 * np.array([250.0, 204.0, 21.0], dtype=np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def _render_seg_overlay(
    base_arr: np.ndarray,
    prob_map: np.ndarray,
    binary_mask: np.ndarray,
    gt_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Render (contour+fill overlay RGB, probability heatmap RGB)."""
    base_f = base_arr.astype(np.float32)
    mask_b = binary_mask > 0
    # Contour of predicted binary mask
    eroded = binary_erosion(mask_b, structure=np.ones((3, 3), dtype=bool))
    contour = mask_b ^ eroded

    overlay = base_f.copy()
    # Semi-transparent cyan-emerald lesion fill
    overlay[mask_b] = 0.62 * overlay[mask_b] + 0.38 * np.array([16.0, 185.0, 129.0], dtype=np.float32)
    overlay[contour] = np.array([52.0, 211.0, 153.0], dtype=np.float32)

    if gt_mask is not None and np.any(gt_mask > 0):
        gt_b = gt_mask > 0
        gt_contour = gt_b ^ binary_erosion(gt_b, structure=np.ones((3, 3), dtype=bool))
        # High-visibility magenta contour for reference ground-truth mask when evaluating sample scans
        overlay[gt_contour] = np.array([244.0, 63.0, 94.0], dtype=np.float32)

    # Probability heatmap blended cleanly over grayscale base
    p = np.clip(prob_map, 0.0, 1.0)[..., None]
    # Viridis-inspired clinical ramp (deep navy -> teal -> amber -> crimson)
    r = np.clip(255.0 * np.power(p, 0.75), 0.0, 255.0)
    g = np.clip(255.0 * (1.0 - np.abs(p - 0.55) * 1.8), 0.0, 255.0)
    b = np.clip(255.0 * (1.0 - p), 0.0, 255.0)
    heat = np.concatenate([r, g, b], axis=-1)
    alpha = np.clip(p * 0.75, 0.05, 0.75)
    heatmap_rgb = (1.0 - alpha) * base_f + alpha * heat

    return np.clip(overlay, 0, 255).astype(np.uint8), np.clip(heatmap_rgb, 0, 255).astype(np.uint8)


def _compute_pairwise_dice_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> Tuple[float, float]:
    a = mask_a > 0
    b = mask_b > 0
    sa = int(np.sum(a))
    sb = int(np.sum(b))
    inter = int(np.sum(a & b))
    union = int(np.sum(a | b))
    dsc = float(2.0 * inter / (sa + sb)) if (sa + sb) > 0 else 1.0
    iou = float(inter / union) if union > 0 else 1.0
    return dsc, iou


def _compute_boundary_iou(pred: np.ndarray, target: np.ndarray, d: int = 2) -> float:
    p_b = pred > 0
    t_b = target > 0
    ps, ts = int(np.sum(p_b)), int(np.sum(t_b))
    if ps == 0 and ts == 0:
        return 1.0
    if ps == 0 or ts == 0:
        return 0.0
    struct = np.ones((2 * d + 1, 2 * d + 1), dtype=bool)
    b_t = t_b ^ binary_erosion(t_b, structure=struct)
    b_p = p_b ^ binary_erosion(p_b, structure=struct)
    inter = int(np.sum(b_t & b_p))
    union = int(np.sum(b_t | b_p))
    return float(inter / union) if union > 0 else (1.0 if inter == 0 else 0.0)


def _compute_tripartition_metrics(raw_arr: np.ndarray, mod_arr: np.ndarray, dilated_mask: np.ndarray) -> Dict[str, Any]:
    raw_f = raw_arr.astype(np.float64)
    mod_f = mod_arr.astype(np.float64)
    diff = np.abs(raw_f - mod_f)

    ext = ~dilated_mask
    ext_mae = float(np.mean(diff[ext])) if np.any(ext) else 0.0
    if ext_mae == 0.0:
        ext_psnr: Optional[float] = None  # Exact mathematical conservation (infinity)
    else:
        ext_mse = float(np.mean((raw_f[ext] - mod_f[ext]) ** 2))
        ext_psnr = float(20.0 * np.log10(255.0 / np.sqrt(ext_mse))) if ext_mse > 0 else None

    if np.any(dilated_mask):
        in_mask_mae = float(np.mean(diff[dilated_mask]))
        # 10px surrounding band for Local Texture Variance comparison
        band_outer = binary_dilation(dilated_mask, iterations=10) & (~dilated_mask)
        var_in = float(np.var(mod_f[dilated_mask]))
        var_band = float(np.var(raw_f[band_outer])) if np.any(band_outer) else float(np.var(raw_f))
        delta_ltv = float(abs(var_in - var_band))
    else:
        in_mask_mae = 0.0
        delta_ltv = 0.0

    return {
        "exterior_mae": round(ext_mae, 6),
        "exterior_psnr_db": round(ext_psnr, 2) if ext_psnr is not None else "inf",
        "in_mask_mae": round(in_mask_mae, 3),
        "delta_ltv": round(delta_ltv, 2),
    }


def run_three_arm_inference(
    raw_arr: np.ndarray,
    image_meta: Dict[str, Any],
    registry: ModelRegistry,
    cfg: ServingConfig,
    seg_seed_mode: str = "ensemble",
    include_classification: bool = True,
    cls_backbone: str = "convnext_small",
    cls_seed_mode: str = "ensemble",
    gt_tumour_mask: Optional[np.ndarray] = None,
    gt_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run synchronized 3-arm preprocessing, segmentation, and optional classification on CPU."""
    request_id = str(uuid.uuid4())
    total_t0 = time.perf_counter()
    trace: List[Dict[str, Any]] = []

    h_orig, w_orig = raw_arr.shape[:2]
    total_pixels = int(h_orig * w_orig)

    # 1. Caliper Artifact Extraction & QC
    t0 = time.perf_counter()
    caliper_mask, detected_categories = extract_caliper_candidate_mask(raw_arr)
    dilated_caliper = dilate_binary_mask(caliper_mask, radius=cfg.dilation_radius)
    qc = evaluate_artifact_qc(
        image_id=str(image_meta.get("sanitized_filename", "upload")),
        artifact_mask=caliper_mask,
        tumor_mask=gt_tumour_mask,
        detected_categories=detected_categories,
    )
    caliper_ms = (time.perf_counter() - t0) * 1000.0
    trace.append({
        "stage": "caliper_extraction_qc",
        "duration_ms": round(caliper_ms, 2),
        "detail": (
            f"Detected {qc.pixel_count} core px ({int(np.sum(dilated_caliper))} px dilated r={cfg.dilation_radius}); "
            f"categories={detected_categories or ['none']}; QC={qc.qc_status}"
        ),
    })

    # 2. Generate Three Preprocessing Arms
    t0 = time.perf_counter()
    inpainter = OpenCVInpainter(method="telea", inpaint_radius=3)
    arm_arrays = {
        "arm_a_raw": apply_arm_a(raw_arr),
        "arm_b_inpainted": apply_arm_b(raw_arr, caliper_mask, inpainter=inpainter, dilation_radius=cfg.dilation_radius),
        "arm_c_masked": apply_arm_c(raw_arr, caliper_mask, fill_value=0, dilation_radius=cfg.dilation_radius),
    }
    prep_ms = (time.perf_counter() - t0) * 1000.0
    integrity_metrics = {
        "arm_a_raw": _compute_tripartition_metrics(raw_arr, arm_arrays["arm_a_raw"], dilated_caliper),
        "arm_b_inpainted": _compute_tripartition_metrics(raw_arr, arm_arrays["arm_b_inpainted"], dilated_caliper),
        "arm_c_masked": _compute_tripartition_metrics(raw_arr, arm_arrays["arm_c_masked"], dilated_caliper),
    }
    trace.append({
        "stage": "three_arm_preprocessing",
        "duration_ms": round(prep_ms, 2),
        "detail": (
            f"Arm B Telea MAE_ext={integrity_metrics['arm_b_inpainted']['exterior_mae']}, "
            f"dLTV={integrity_metrics['arm_b_inpainted']['delta_ltv']} | "
            f"Arm C Zero-Mask MAE_ext={integrity_metrics['arm_c_masked']['exterior_mae']}, "
            f"dLTV={integrity_metrics['arm_c_masked']['delta_ltv']}"
        ),
    })

    # 3. Segmentation Inference Across Arms (and Seeds / Active Slot)
    arm_outputs: Dict[str, Dict[str, Any]] = {}
    pred_masks_orig: Dict[str, np.ndarray] = {}

    for arm in ARMS:
        proc_arr = arm_arrays[arm]
        t_tensor0 = time.perf_counter()
        proc_pil = Image.fromarray(proc_arr).resize((cfg.segmentation_resolution, cfg.segmentation_resolution), Image.BILINEAR)
        proc_np = np.array(proc_pil, dtype=np.float32) / 255.0
        norm_img = (proc_np - IMAGENET_MEAN) / IMAGENET_STD
        tensor_img = torch.from_numpy(norm_img).permute(2, 0, 1).unsqueeze(0).float()
        prep_tensor_ms = (time.perf_counter() - t_tensor0) * 1000.0

        seg_descriptors = registry.resolve_segmentation_models(arm=arm, seed_mode=seg_seed_mode)
        if not seg_descriptors:
            raise RuntimeError(f"No segmentation checkpoint resolved for arm={arm}, seed_mode={seg_seed_mode}")

        seed_probs_512: List[np.ndarray] = []
        per_seed_details: List[Dict[str, Any]] = []

        for seg_desc in seg_descriptors:
            model_key = seg_desc.key
            model, desc, cache_hit, load_ms = registry.get_or_load(model_key)
            t_fwd0 = time.perf_counter()
            with torch.inference_mode():
                logits = model(tensor_img)
                probs = torch.sigmoid(logits)[0, 0].cpu().numpy()
            fwd_ms = (time.perf_counter() - t_fwd0) * 1000.0

            seed_bin_512 = (probs > 0.5).astype(np.uint8)
            seed_area_pct = round(100.0 * float(np.mean(seed_bin_512)), 3)
            seed_probs_512.append(probs)
            per_seed_details.append({
                "seed": desc.seed,
                "model_key": model_key,
                "best_epoch": desc.metrics.get("best_epoch"),
                "val_loss": round(float(desc.metrics.get("best_val_loss", 0.0)), 4) if desc.metrics.get("best_val_loss") else None,
                "cache_hit": cache_hit,
                "load_ms": round(load_ms, 2),
                "forward_ms": round(fwd_ms, 2),
                "pred_area_pct": seed_area_pct,
                "mean_prob": round(float(np.mean(probs)), 4),
            })
            trace.append({
                "stage": f"seg_{arm}_seed{desc.seed}",
                "duration_ms": round(load_ms + fwd_ms, 2),
                "detail": (
                    f"cache_hit={cache_hit}, load={load_ms:.1f}ms, forward={fwd_ms:.1f}ms, "
                    f"tensor={tuple(tensor_img.shape)}, area={seed_area_pct:.2f}%, max_p={float(np.max(probs)):.3f}"
                ),
            })

        mean_probs_512 = np.mean(np.stack(seed_probs_512, axis=0), axis=0)
        pred_512 = (mean_probs_512 > 0.5).astype(np.uint8)
        pred_orig = np.array(Image.fromarray(pred_512).resize((w_orig, h_orig), Image.NEAREST)) > 0
        prob_orig = np.array(Image.fromarray(mean_probs_512.astype(np.float32)).resize((w_orig, h_orig), Image.BILINEAR))

        pred_masks_orig[arm] = pred_orig
        pred_pixels = int(np.sum(pred_orig))
        caliper_pixels_dil = int(np.sum(dilated_caliper))
        in_caliper_pos = int(np.sum(pred_orig & dilated_caliper)) if caliper_pixels_dil > 0 else 0
        in_caliper_coverage = (in_caliper_pos / caliper_pixels_dil) if caliper_pixels_dil > 0 else None

        overlay_rgb, heat_rgb = _render_seg_overlay(proc_arr, prob_orig, pred_orig, gt_mask=gt_tumour_mask)

        gt_metrics = None
        if gt_tumour_mask is not None:
            gt_b = gt_tumour_mask > 0
            if np.any(gt_b):
                dsc_gt, iou_gt = _compute_pairwise_dice_iou(pred_orig, gt_b)
                biou_gt = _compute_boundary_iou(pred_orig, gt_b, d=2)
                overlap_gt = gt_b & dilated_caliper
                lpr_gt = float(np.sum(pred_orig & overlap_gt) / np.sum(overlap_gt)) if np.any(overlap_gt) else None
                gt_metrics = {
                    "type": "tumour",
                    "dsc": round(dsc_gt, 4),
                    "iou": round(iou_gt, 4),
                    "boundary_iou_d2": round(biou_gt, 4),
                    "lpr": round(lpr_gt, 4) if lpr_gt is not None else None,
                }
            else:
                gt_metrics = {
                    "type": "normal_ovary",
                    "clean_rejection": pred_pixels == 0,
                    "false_positive_pixels": pred_pixels,
                    "false_positive_area_pct": round(100.0 * pred_pixels / total_pixels, 3),
                }

        arm_outputs[arm] = {
            "arm": arm,
            "label": ARM_LABELS[arm],
            "seed_mode": seg_seed_mode,
            "tensor_prep_ms": round(prep_tensor_ms, 2),
            "per_seed": per_seed_details,
            "predicted_pixels": pred_pixels,
            "predicted_area_pct": round(100.0 * pred_pixels / total_pixels, 3),
            "detected_positive_mass": pred_pixels > 0,
            "mean_probability_global": round(float(np.mean(prob_orig)), 4),
            "max_probability": round(float(np.max(prob_orig)), 4),
            "mean_probability_in_mask": round(float(np.mean(prob_orig[pred_orig])), 4) if pred_pixels > 0 else 0.0,
            "in_caliper_positive_pixels": in_caliper_pos,
            "in_caliper_coverage_ratio": round(in_caliper_coverage, 4) if in_caliper_coverage is not None else None,
            "integrity": integrity_metrics[arm],
            "ground_truth_metrics": gt_metrics,
            "images": {
                "preprocessed_b64": _encode_png_b64(proc_arr),
                "overlay_b64": _encode_png_b64(overlay_rgb),
                "heatmap_b64": _encode_png_b64(heat_rgb),
            },
        }

    # 4. Pairwise Inter-Arm Agreement & In-Caliper Sensitivity Proxy
    inter_arm = {}
    for label_key, a_key, b_key in [
        ("c_vs_b", "arm_c_masked", "arm_b_inpainted"),
        ("c_vs_a", "arm_c_masked", "arm_a_raw"),
        ("b_vs_a", "arm_b_inpainted", "arm_a_raw"),
    ]:
        dsc_val, iou_val = _compute_pairwise_dice_iou(pred_masks_orig[a_key], pred_masks_orig[b_key])
        area_delta_pct = arm_outputs[a_key]["predicted_area_pct"] - arm_outputs[b_key]["predicted_area_pct"]
        inter_arm[label_key] = {
            "dsc": round(dsc_val, 4),
            "iou": round(iou_val, 4),
            "area_delta_pct": round(area_delta_pct, 3),
        }

    # Relative In-Caliper Sensitivity Proxy when dilated caliper exists
    union_lesion_caliper = (
        pred_masks_orig["arm_a_raw"] | pred_masks_orig["arm_b_inpainted"] | pred_masks_orig["arm_c_masked"]
    ) & dilated_caliper
    caliper_union_count = int(np.sum(union_lesion_caliper))
    for arm in ARMS:
        if caliper_union_count > 0:
            arm_outputs[arm]["relative_in_caliper_recall"] = round(
                float(np.sum(pred_masks_orig[arm] & union_lesion_caliper) / caliper_union_count), 4
            )
        else:
            arm_outputs[arm]["relative_in_caliper_recall"] = None

    # 5. Optional Classification Inference (Malignancy Risk Score)
    classification_results: Dict[str, Any] = {
        "enabled": include_classification,
        "requested_backbone": cls_backbone,
        "requested_seed_mode": cls_seed_mode,
        "arms": {},
    }
    if include_classification:
        target_backbones = list(CLS_BACKBONES) if cls_backbone == "both" else [cls_backbone]
        for arm in ARMS:
            proc_arr = arm_arrays[arm]
            pil_256 = Image.fromarray(proc_arr).resize(
                (cfg.classification_resolution, cfg.classification_resolution), Image.BILINEAR
            )
            np_256 = np.array(pil_256, dtype=np.float32) / 255.0
            norm_256 = (np_256 - IMAGENET_MEAN) / IMAGENET_STD
            cls_tensor = torch.from_numpy(norm_256).permute(2, 0, 1).unsqueeze(0).float()

            arm_cls_by_backbone: Dict[str, Any] = {}
            for bb in target_backbones:
                descs = registry.available_classification_models(arm=arm, backbone=bb, seed_mode=cls_seed_mode)
                if not descs:
                    arm_cls_by_backbone[bb] = {
                        "status": "unavailable",
                        "reason": f"No checkpoint found for {arm} / {bb} / {cls_seed_mode}",
                    }
                    continue

                seed_entries: List[Dict[str, Any]] = []
                cal_probs: List[float] = []
                uncal_probs: List[float] = []
                bin_logits_list: List[float] = []

                for desc in descs:
                    model, _, cache_hit, load_ms = registry.get_or_load(desc.key)
                    t_fwd0 = time.perf_counter()
                    with torch.inference_mode():
                        out_logits = model(cls_tensor)[0].cpu().numpy()
                    fwd_ms = (time.perf_counter() - t_fwd0) * 1000.0
                    l0, l1 = float(out_logits[0]), float(out_logits[1])
                    bin_logit = l1 - l0
                    temp_t = float(desc.metrics.get("optimal_temperature", 1.0) or 1.0)
                    p_uncal = float(1.0 / (1.0 + np.exp(-bin_logit)))
                    p_cal = float(1.0 / (1.0 + np.exp(-(bin_logit / max(temp_t, 1e-4)))))

                    cal_probs.append(p_cal)
                    uncal_probs.append(p_uncal)
                    bin_logits_list.append(bin_logit)
                    seed_entries.append({
                        "seed": desc.seed,
                        "model_key": desc.key,
                        "source": desc.source,
                        "optimal_temperature": round(temp_t, 4),
                        "raw_logits": [round(l0, 5), round(l1, 5)],
                        "binary_logit": round(bin_logit, 5),
                        "uncalibrated_prob": round(p_uncal, 5),
                        "calibrated_prob": round(p_cal, 5),
                        "cache_hit": cache_hit,
                        "load_ms": round(load_ms, 2),
                        "forward_ms": round(fwd_ms, 2),
                    })
                    trace.append({
                        "stage": f"cls_{arm}_{bb}_seed{desc.seed}",
                        "duration_ms": round(load_ms + fwd_ms, 2),
                        "detail": (
                            f"T*={temp_t:.3f}, logit={bin_logit:.3f}, p_cal={p_cal:.4f}, "
                            f"cache_hit={cache_hit}, forward={fwd_ms:.1f}ms"
                        ),
                    })

                mean_cal = float(np.mean(cal_probs))
                mean_uncal = float(np.mean(uncal_probs))
                arm_cls_by_backbone[bb] = {
                    "status": "ok",
                    "seeds_evaluated": len(seed_entries),
                    "mean_binary_logit": round(float(np.mean(bin_logits_list)), 5),
                    "mean_uncalibrated_prob": round(mean_uncal, 5),
                    "mean_calibrated_prob": round(mean_cal, 5),
                    "predicted_class": "Malignant (High Risk)" if mean_cal >= 0.5 else "Benign (Low Risk)",
                    "risk_tier": "HIGH" if mean_cal >= 0.5 else ("BORDERLINE" if mean_cal >= 0.2 else "LOW"),
                    "per_seed": seed_entries,
                }
            classification_results["arms"][arm] = arm_cls_by_backbone

    total_ms = (time.perf_counter() - total_t0) * 1000.0
    trace.append({
        "stage": "total_pipeline",
        "duration_ms": round(total_ms, 2),
        "detail": f"Completed 3-arm inference for {image_meta.get('sanitized_filename')} ({w_orig}x{h_orig}).",
    })

    caliper_overlay_rgb = _render_caliper_overlay(raw_arr, caliper_mask, dilated_caliper)
    caliper_mask_vis = np.stack([caliper_mask * 255] * 3, axis=-1)

    return {
        "request_id": request_id,
        "timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "total_duration_ms": round(total_ms, 2),
        "device": "cpu (ARM64 PyTorch)",
        "clinical_disclaimer": (
            "Research benchmark decision-support output only. Not cleared or intended as a "
            "standalone clinical diagnosis."
        ),
        "input_metadata": image_meta,
        "ground_truth_metadata": gt_metadata,
        "caliper_analysis": {
            "has_artifact": qc.has_artifact,
            "core_pixels": int(qc.pixel_count),
            "dilated_pixels": int(np.sum(dilated_caliper)),
            "mask_ratio": round(float(qc.mask_ratio), 6),
            "detected_categories": qc.detected_categories,
            "qc_status": qc.qc_status,
            "qc_notes": qc.qc_notes,
            "caliper_overlay_b64": _encode_png_b64(caliper_overlay_rgb),
            "caliper_mask_b64": _encode_png_b64(caliper_mask_vis),
        },
        "arms": arm_outputs,
        "inter_arm_comparison": inter_arm,
        "classification": classification_results,
        "trace_logs": trace,
    }
