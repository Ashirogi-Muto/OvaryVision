export interface HealthResponse {
  status: string;
  timestamp_utc: string;
  device: string;
  torch_version: string;
  bind: string;
  segmentation_models_available: number;
  classification_models_available: number;
  models_loaded_in_ram: number;
  max_cached_models: number;
  heldout_test_samples: number;
}

export interface ModelDescriptor {
  key: string;
  task: 'segmentation' | 'classification';
  arm: string;
  backbone: string;
  seed: number;
  checkpoint_relpath: string;
  size_mb: number;
  metrics: Record<string, unknown>;
  source: string;
  loaded_in_ram: boolean;
  is_active_slot?: boolean;
}

export interface TraceLogEntry {
  stage: string;
  duration_ms: number;
  detail: string;
}

export interface IntegrityMetrics {
  exterior_mae: number;
  exterior_psnr_db: number | string;
  in_mask_mae: number;
  delta_ltv: number;
}

export interface GroundTruthMetrics {
  type: 'tumour' | 'normal_ovary';
  dsc?: number;
  iou?: number;
  boundary_iou_d2?: number;
  lpr?: number | null;
  clean_rejection?: boolean;
  false_positive_pixels?: number;
  false_positive_area_pct?: number;
}

export interface PerSeedSegInfo {
  seed: number;
  model_key: string;
  best_epoch: number | null;
  val_loss: number | null;
  cache_hit: boolean;
  load_ms: number;
  forward_ms: number;
  pred_area_pct: number;
  mean_prob: number;
}

export interface ArmSegmentationOutput {
  arm: string;
  label: string;
  seed_mode: string;
  tensor_prep_ms: number;
  per_seed: PerSeedSegInfo[];
  predicted_pixels: number;
  predicted_area_pct: number;
  detected_positive_mass: boolean;
  mean_probability_global: number;
  max_probability: number;
  mean_probability_in_mask: number;
  in_caliper_positive_pixels: number;
  in_caliper_coverage_ratio: number | null;
  relative_in_caliper_recall: number | null;
  integrity: IntegrityMetrics;
  ground_truth_metrics: GroundTruthMetrics | null;
  images: {
    preprocessed_b64: string;
    overlay_b64: string;
    heatmap_b64: string;
  };
}

export interface ClassificationSeedEntry {
  seed: number;
  model_key: string;
  source: string;
  optimal_temperature: number;
  raw_logits: [number, number];
  binary_logit: number;
  uncalibrated_prob: number;
  calibrated_prob: number;
  cache_hit: boolean;
  load_ms: number;
  forward_ms: number;
}

export interface ClassificationBackboneResult {
  status: 'ok' | 'unavailable';
  reason?: string;
  seeds_evaluated?: number;
  mean_binary_logit?: number;
  mean_uncalibrated_prob?: number;
  mean_calibrated_prob?: number;
  predicted_class?: string;
  risk_tier?: 'HIGH' | 'BORDERLINE' | 'LOW';
  per_seed?: ClassificationSeedEntry[];
}

export interface InferenceResponse {
  request_id: string;
  timestamp_utc: string;
  total_duration_ms: number;
  device: string;
  clinical_disclaimer: string;
  input_metadata: {
    sanitized_filename: string;
    format: string;
    width: number;
    height: number;
    channels: number;
    byte_size: number;
    sha256: string;
  };
  ground_truth_metadata: {
    image_id: string;
    split_role: string;
    fine_grained_class: string;
    diagnostic_label: number;
    is_normal_ovary: boolean;
  } | null;
  caliper_analysis: {
    has_artifact: boolean;
    core_pixels: number;
    dilated_pixels: number;
    mask_ratio: number;
    detected_categories: string[];
    qc_status: string;
    qc_notes: string;
    caliper_overlay_b64: string;
    caliper_mask_b64: string;
  };
  arms: Record<string, ArmSegmentationOutput>;
  inter_arm_comparison: Record<
    string,
    {
      dsc: number;
      iou: number;
      area_delta_pct: number;
    }
  >;
  classification: {
    enabled: boolean;
    requested_backbone: string;
    requested_seed_mode: string;
    arms: Record<string, Record<string, ClassificationBackboneResult>>;
  };
  trace_logs: TraceLogEntry[];
}

export interface SampleScanItem {
  image_id: string;
  fine_grained_class: string;
  diagnostic_label: number;
  is_normal: boolean;
}

export interface LogFileEntry {
  id: string;
  name: string;
  category: string;
  size_bytes: number;
  modified_utc: string;
}

export interface LogContentResponse {
  log_id: string;
  total_lines: number;
  returned_lines: number;
  size_bytes: number;
  lines: string[];
}

export interface InferenceHistoryRecord {
  request_id: string;
  timestamp_utc: string;
  filename: string;
  dimensions: string;
  seg_seed_mode: string;
  cls_backbone: string;
  cls_seed_mode: string;
  total_duration_ms: number;
  caliper_pixels: number;
  qc_status: string;
  arm_a_area_pct: number;
  arm_b_area_pct: number;
  arm_c_area_pct: number;
  dsc_c_vs_b: number;
  trace_count: number;
  trace_logs: TraceLogEntry[];
}
