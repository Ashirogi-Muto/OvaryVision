import React, { useEffect, useState } from 'react';
import { Download, Layers, Play, RefreshCw, Upload } from 'lucide-react';
import {
  fetchSampleScans,
  runImageInference,
  runSampleInference,
} from '../api';
import { ARM_ORDER, MAX_UPLOAD_BYTES } from '../config';
import type { InferenceResponse, SampleScanItem } from '../types';

type ViewLayer = 'overlay' | 'heatmap' | 'preprocessed';

export const InferenceStudio: React.FC<{ onInferenceComplete: () => void }> = ({
  onInferenceComplete,
}) => {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [samples, setSamples] = useState<SampleScanItem[]>([]);
  const [selectedSampleId, setSelectedSampleId] = useState<string>('');
  const [segSeed, setSegSeed] = useState<string>('active');
  const [includeCls, setIncludeCls] = useState<boolean>(true);
  const [clsBackbone, setClsBackbone] = useState<string>('convnext_small');
  const [clsSeed, setClsSeed] = useState<string>('active');
  const [showBinaryCaliper, setShowBinaryCaliper] = useState<boolean>(false);
  const [viewLayer, setViewLayer] = useState<ViewLayer>('overlay');
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<InferenceResponse | null>(null);

  useEffect(() => {
    fetchSampleScans(200)
      .then((res) => setSamples(res.samples))
      .catch(() => {
        /* ignore optional sample index failure if offline */
      });
  }, []);

  useEffect(() => {
    if (!selectedFile) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(selectedFile);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [selectedFile]);

  const handleFilePick = (file: File | null) => {
    setError(null);
    if (!file) return;
    if (file.size > MAX_UPLOAD_BYTES) {
      setError(`File exceeds 10 MB limit (${(file.size / (1024 * 1024)).toFixed(2)} MB).`);
      return;
    }
    setSelectedFile(file);
    setSelectedSampleId('');
  };

  const handleRunUpload = async () => {
    if (!selectedFile) return;
    setLoading(true);
    setError(null);
    try {
      const res = await runImageInference({
        file: selectedFile,
        segSeed,
        includeClassification: includeCls,
        clsBackbone,
        clsSeed,
      });
      setResult(res);
      onInferenceComplete();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Inference request failed.');
    } finally {
      setLoading(false);
    }
  };

  const handleRunSample = async (sampleId: string) => {
    if (!sampleId) return;
    setLoading(true);
    setError(null);
    setSelectedFile(null);
    setSelectedSampleId(sampleId);
    try {
      const res = await runSampleInference({
        imageId: sampleId,
        segSeed,
        includeClassification: includeCls,
        clsBackbone,
        clsSeed,
      });
      setResult(res);
      onInferenceComplete();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Sample inference request failed.');
    } finally {
      setLoading(false);
    }
  };

  const downloadJsonReport = () => {
    if (!result) return;
    const blob = new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `ovaryvision_report_${result.request_id.slice(0, 8)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div>
      {error && <div className="error-box">{error}</div>}

      <div className="card">
        <div className="card-title">
          <span>Submit Ultrasound Scan &amp; Configure 3-Arm Inference</span>
          {result && (
            <button type="button" className="btn btn-secondary" onClick={downloadJsonReport}>
              <Download size={14} /> Export JSON Report
            </button>
          )}
        </div>

        <div className="controls-grid">
          <div>
            <label
              htmlFor="scan-upload-input"
              className="dropzone"
              style={{ display: 'block' }}
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                handleFilePick(e.dataTransfer.files?.[0] || null);
              }}
            >
              <Upload size={22} style={{ color: 'var(--accent)', marginBottom: 6 }} />
              <div style={{ fontWeight: 600, fontSize: '0.9rem' }}>
                {selectedFile
                  ? `${selectedFile.name} (${(selectedFile.size / 1024).toFixed(1)} KB)`
                  : 'Drop an ovarian ultrasound scan here, or click to select'}
              </div>
              <div style={{ color: 'var(--muted)', fontSize: '0.77rem', marginTop: 4 }}>
                PNG, JPEG, BMP, TIFF · Max 10 MB · EXIF stripped in RAM (zero disk retention)
              </div>
              <input
                id="scan-upload-input"
                type="file"
                accept=".png,.jpg,.jpeg,.bmp,.tif,.tiff,image/png,image/jpeg,image/bmp,image/tiff"
                style={{ display: 'none' }}
                onChange={(e) => handleFilePick(e.target.files?.[0] || null)}
              />
            </label>

            {previewUrl && (
              <div style={{ marginTop: 10, display: 'flex', alignItems: 'center', gap: 12 }}>
                <img
                  src={previewUrl}
                  alt="Selected upload preview"
                  style={{ height: 56, borderRadius: 6, border: '1px solid var(--border)' }}
                />
                <span style={{ fontSize: '0.78rem', color: 'var(--muted)' }}>
                  Ready to evaluate across Arm A (Raw), Arm B (Harmonic Inpainted), and Arm C (Zero-Masked)
                </span>
              </div>
            )}
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <div className="form-grid">
              <label className="field">
                Segmentation Mode (U-Net)
                <select value={segSeed} onChange={(e) => setSegSeed(e.target.value)}>
                  <option value="active">Active Registry Slot (Default)</option>
                  <option value="ensemble">3-Seed Ensemble (All 9 models)</option>
                  <option value="42">Seed 42</option>
                  <option value="1337">Seed 1337 (Best Val Loss)</option>
                  <option value="2026">Seed 2026</option>
                </select>
              </label>

              <label className="field">
                Classification Risk Model
                <select
                  value={includeCls ? clsBackbone : 'off'}
                  onChange={(e) => {
                    if (e.target.value === 'off') {
                      setIncludeCls(false);
                    } else {
                      setIncludeCls(true);
                      setClsBackbone(e.target.value);
                    }
                  }}
                >
                  <option value="convnext_small">ConvNeXt-Small (256x256)</option>
                  <option value="efficientnet_b3">EfficientNet-B3 (256x256)</option>
                  <option value="both">Both Backbones</option>
                  <option value="active">Active Registry Slot</option>
                  <option value="off">Disabled (Segmentation Only)</option>
                </select>
              </label>

              <label className="field">
                Classification Mode / Seed
                <select
                  value={clsSeed}
                  disabled={!includeCls}
                  onChange={(e) => setClsSeed(e.target.value)}
                >
                  <option value="active">Active Registry Slot</option>
                  <option value="ensemble">3-Seed Ensemble</option>
                  <option value="42">Seed 42</option>
                  <option value="1337">Seed 1337</option>
                  <option value="2026">Seed 2026</option>
                </select>
              </label>

              <label className="field">
                Quick Test Held-Out Scan (MMOTU Test)
                <select
                  value={selectedSampleId}
                  onChange={(e) => handleRunSample(e.target.value)}
                  disabled={loading}
                >
                  <option value="">-- Select held-out scan --</option>
                  {samples.map((s) => (
                    <option key={s.image_id} value={s.image_id}>
                      ID #{s.image_id} · {s.fine_grained_class} ({s.diagnostic_label === 1 ? 'Malignant' : 'Benign'})
                    </option>
                  ))}
                </select>
              </label>
            </div>

            <div style={{ display: 'flex', gap: 10, marginTop: 4 }}>
              <button
                type="button"
                className="btn btn-primary"
                style={{ flex: 1 }}
                disabled={!selectedFile || loading}
                onClick={handleRunUpload}
              >
                {loading ? <RefreshCw size={15} className="spin" /> : <Play size={15} />}
                {loading ? 'Running CPU Inference Across Arms...' : 'Run 3-Arm Model Inference'}
              </button>
              {selectedSampleId && (
                <button
                  type="button"
                  className="btn btn-secondary"
                  disabled={loading}
                  onClick={() => handleRunSample(selectedSampleId)}
                >
                  Re-run #{selectedSampleId}
                </button>
              )}
            </div>
          </div>
        </div>
      </div>

      {result && (
        <>
          <div className="card">
            <div className="card-title">
              <span>
                Synchronized 3-Arm Visual Output · {result.input_metadata.sanitized_filename} (
                {result.input_metadata.width}×{result.input_metadata.height})
              </span>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <span className="badge badge-info">{result.total_duration_ms.toFixed(0)} ms</span>
                <div style={{ display: 'inline-flex', gap: 4 }}>
                  {(['overlay', 'heatmap', 'preprocessed'] as ViewLayer[]).map((layer) => (
                    <button
                      key={layer}
                      type="button"
                      className={`tab-btn ${viewLayer === layer ? 'active' : ''}`}
                      style={{ padding: '4px 10px', fontSize: '0.76rem' }}
                      onClick={() => setViewLayer(layer)}
                    >
                      <Layers size={12} />
                      {layer === 'overlay' ? 'Mask Overlay' : layer === 'heatmap' ? 'Prob Heatmap' : 'Preprocessed'}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div
              style={{
                display: 'flex',
                flexWrap: 'wrap',
                gap: 12,
                marginBottom: 12,
                fontSize: '0.77rem',
                color: 'var(--muted)',
              }}
            >
              <span>
                Input: <strong className="mono">{result.input_metadata.format}</strong> ({result.input_metadata.channels}ch,{' '}
                {(result.input_metadata.byte_size / 1024).toFixed(1)} KB)
              </span>
              <span>
                SHA-256: <code className="mono">{result.input_metadata.sha256.slice(0, 16)}…</code>
              </span>
              <span>
                Device: <strong className="mono">{result.device}</strong> · {result.timestamp_utc}
              </span>
              <span>
                Artifact QC: <em>{result.caliper_analysis.qc_notes}</em>
              </span>
            </div>

            {result.ground_truth_metadata && (
              <div style={{ marginBottom: 12, fontSize: '0.82rem', color: 'var(--muted)' }}>
                Held-out test ground truth: <strong>{result.ground_truth_metadata.fine_grained_class}</strong>{' '}
                (Label:{' '}
                <span className={`badge ${result.ground_truth_metadata.diagnostic_label === 1 ? 'badge-err' : 'badge-ok'}`}>
                  {result.ground_truth_metadata.diagnostic_label === 1 ? 'Malignant (1)' : 'Benign (0)'}
                </span>
                ) · Magenta contour marks ground truth tumour boundary.
              </div>
            )}

            <div className="arm-grid">
              <div className="scan-card">
                <div className="scan-card-header">
                  <span>Extracted Caliper Mask</span>
                  <div style={{ display: 'inline-flex', gap: 6, alignItems: 'center' }}>
                    <button
                      type="button"
                      className="btn btn-secondary"
                      style={{ padding: '2px 7px', fontSize: '0.7rem' }}
                      onClick={() => setShowBinaryCaliper((v) => !v)}
                    >
                      {showBinaryCaliper ? 'Overlay' : 'Binary'}
                    </button>
                    <span className={`badge ${result.caliper_analysis.qc_status === 'PASSED' ? 'badge-ok' : 'badge-warn'}`}>
                      {result.caliper_analysis.qc_status}
                    </span>
                  </div>
                </div>
                <div className="scan-img-wrap">
                  <img
                    src={`data:image/png;base64,${
                      showBinaryCaliper
                        ? result.caliper_analysis.caliper_mask_b64
                        : result.caliper_analysis.caliper_overlay_b64
                    }`}
                    alt="Extracted clinician caliper artifact mask"
                  />
                </div>
                <div className="scan-metrics">
                  <div className="metric-row">
                    <span className="k">Core / Dilated (r=2px)</span>
                    <span className="v">
                      {result.caliper_analysis.core_pixels} / {result.caliper_analysis.dilated_pixels} px
                    </span>
                  </div>
                  <div className="metric-row">
                    <span className="k">Artifact Area Ratio</span>
                    <span className="v">{(result.caliper_analysis.mask_ratio * 100).toFixed(3)}%</span>
                  </div>
                  <div className="metric-row">
                    <span className="k">Detected Features</span>
                    <span className="v">
                      {result.caliper_analysis.detected_categories.length > 0
                        ? result.caliper_analysis.detected_categories.join(', ')
                        : 'none'}
                    </span>
                  </div>
                </div>
              </div>

              {ARM_ORDER.map((armKey) => {
                const arm = result.arms[armKey];
                const imgB64 =
                  viewLayer === 'overlay'
                    ? arm.images.overlay_b64
                    : viewLayer === 'heatmap'
                      ? arm.images.heatmap_b64
                      : arm.images.preprocessed_b64;
                return (
                  <div key={armKey} className="scan-card">
                    <div className="scan-card-header">
                      <span>{arm.label}</span>
                      <span className={`badge ${arm.detected_positive_mass ? 'badge-info' : 'badge-ok'}`}>
                        {arm.predicted_area_pct}% area
                      </span>
                    </div>
                    <div className="scan-img-wrap">
                      <img src={`data:image/png;base64,${imgB64}`} alt={`${arm.label} ${viewLayer}`} />
                    </div>
                    <div className="scan-metrics">
                      <div className="metric-row">
                        <span className="k">Predicted Tumour</span>
                        <span className="v">
                          {arm.predicted_pixels.toLocaleString()} px ({arm.predicted_area_pct}%)
                        </span>
                      </div>
                      <div className="metric-row">
                        <span className="k">Prob (Max / Mask / Global)</span>
                        <span className="v">
                          {arm.max_probability.toFixed(3)} / {arm.mean_probability_in_mask.toFixed(3)} /{' '}
                          {arm.mean_probability_global.toFixed(4)}
                        </span>
                      </div>
                      <div className="metric-row">
                        <span className="k">In-Caliper Px / Cov / Rel</span>
                        <span className="v">
                          {arm.in_caliper_positive_pixels} px ·{' '}
                          {arm.in_caliper_coverage_ratio !== null
                            ? `${(arm.in_caliper_coverage_ratio * 100).toFixed(1)}%`
                            : 'N/A'}{' '}
                          /{' '}
                          {arm.relative_in_caliper_recall !== null
                            ? `${(arm.relative_in_caliper_recall * 100).toFixed(1)}%`
                            : 'N/A'}
                        </span>
                      </div>
                      <div className="metric-row">
                        <span className="k">Ext MAE / PSNR / ΔLTV</span>
                        <span className="v">
                          {arm.integrity.exterior_mae} / {String(arm.integrity.exterior_psnr_db)} /{' '}
                          {arm.integrity.delta_ltv}
                        </span>
                      </div>
                      <div className="metric-row">
                        <span className="k">In-Mask MAE</span>
                        <span className="v">{arm.integrity.in_mask_mae}</span>
                      </div>
                      {arm.ground_truth_metrics && (
                        <>
                          <div className="metric-row">
                            <span className="k">
                              {arm.ground_truth_metrics.type === 'tumour' ? 'GT DSC / IoU / LPR' : 'GT Clean Rej'}
                            </span>
                            <span className="v">
                              {arm.ground_truth_metrics.type === 'tumour'
                                ? `${arm.ground_truth_metrics.dsc?.toFixed(4)} / ${arm.ground_truth_metrics.iou?.toFixed(4)} / ${
                                    arm.ground_truth_metrics.lpr != null
                                      ? arm.ground_truth_metrics.lpr.toFixed(4)
                                      : 'N/A'
                                  }`
                                : arm.ground_truth_metrics.clean_rejection
                                  ? 'PASS (0 FP)'
                                  : `FP (${arm.ground_truth_metrics.false_positive_pixels} px, ${arm.ground_truth_metrics.false_positive_area_pct?.toFixed(3)}%)`}
                            </span>
                          </div>
                          {arm.ground_truth_metrics.type === 'tumour' && (
                            <div className="metric-row">
                              <span className="k">GT Boundary IoU (d=2)</span>
                              <span className="v">
                                {arm.ground_truth_metrics.boundary_iou_d2 != null
                                  ? arm.ground_truth_metrics.boundary_iou_d2.toFixed(4)
                                  : 'N/A'}
                              </span>
                            </div>
                          )}
                        </>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="controls-grid">
            <div className="card">
              <div className="card-title">Pairwise Inter-Arm Agreement &amp; Classification Risk</div>
              <table className="data-table" style={{ marginBottom: 14 }}>
                <thead>
                  <tr>
                    <th>Comparison</th>
                    <th>Dice (DSC)</th>
                    <th>Jaccard (IoU)</th>
                    <th>Area Δ</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(result.inter_arm_comparison).map(([k, v]) => (
                    <tr key={k}>
                      <td className="mono">{k.replace(/_/g, ' ').toUpperCase()}</td>
                      <td className="mono">{v.dsc.toFixed(4)}</td>
                      <td className="mono">{v.iou.toFixed(4)}</td>
                      <td className="mono">
                        {v.area_delta_pct >= 0 ? `+${v.area_delta_pct}` : v.area_delta_pct}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>

              {result.classification.enabled && (
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Arm / Backbone</th>
                      <th>Calibrated Prob</th>
                      <th>Raw Prob</th>
                      <th>Mean Logit</th>
                      <th>Risk Assessment</th>
                    </tr>
                  </thead>
                  <tbody>
                    {ARM_ORDER.flatMap((armKey) =>
                      Object.entries(result.classification.arms[armKey] || {}).map(([bb, clsRes]) => (
                        <tr key={`${armKey}-${bb}`}>
                          <td className="mono">
                            {armKey.replace('arm_', '').toUpperCase()} · {bb}
                          </td>
                          {clsRes.status === 'ok' ? (
                            <>
                              <td className="mono">{((clsRes.mean_calibrated_prob || 0) * 100).toFixed(2)}%</td>
                              <td className="mono">{((clsRes.mean_uncalibrated_prob || 0) * 100).toFixed(2)}%</td>
                              <td className="mono">{clsRes.mean_binary_logit?.toFixed(3)}</td>
                              <td>
                                <span
                                  className={`badge ${
                                    clsRes.risk_tier === 'HIGH'
                                      ? 'badge-err'
                                      : clsRes.risk_tier === 'BORDERLINE'
                                        ? 'badge-warn'
                                        : 'badge-ok'
                                  }`}
                                >
                                  {clsRes.predicted_class} ({clsRes.seeds_evaluated}s)
                                </span>
                              </td>
                            </>
                          ) : (
                            <td colSpan={4} style={{ color: 'var(--muted)' }}>
                              {clsRes.reason}
                            </td>
                          )}
                        </tr>
                      )),
                    )}
                  </tbody>
                </table>
              )}
            </div>

            <div className="card">
              <div className="card-title">
                <span>Live Per-Request Model Execution Trace</span>
                <span className="badge badge-info">req {result.request_id.slice(0, 8)}</span>
              </div>
              <div className="log-terminal" style={{ maxHeight: 330 }}>
                {result.trace_logs.map((entry, idx) => (
                  <div key={`${entry.stage}-${idx}`} className="log-line">
                    <span style={{ color: 'var(--accent)' }}>[{entry.stage}]</span>{' '}
                    <span style={{ color: 'var(--emerald)' }}>({entry.duration_ms.toFixed(1)} ms)</span>{' '}
                    <span>{entry.detail}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>

          <div className="card">
            <div className="card-title">
              <span>Per-Seed Model Execution Telemetry &amp; Calibration Details</span>
              <span className="badge badge-info">seg={result.arms.arm_a_raw?.seed_mode}</span>
            </div>

            <table className="data-table" style={{ marginBottom: 16 }}>
              <thead>
                <tr>
                  <th>Task / Arm</th>
                  <th>Model Registry Key</th>
                  <th>Epoch / Val Loss</th>
                  <th>Prep / Load / Forward</th>
                  <th>Cache</th>
                  <th>Pred Area % / Mean P</th>
                </tr>
              </thead>
              <tbody>
                {ARM_ORDER.flatMap((armKey) => {
                  const arm = result.arms[armKey];
                  return arm.per_seed.map((ps) => (
                    <tr key={`${armKey}-seg-${ps.model_key}`}>
                      <td className="mono">SEG · {armKey}</td>
                      <td className="mono">{ps.model_key}</td>
                      <td className="mono">
                        ep={ps.best_epoch ?? '—'} · loss={ps.val_loss != null ? ps.val_loss.toFixed(4) : '—'}
                      </td>
                      <td className="mono">
                        {arm.tensor_prep_ms.toFixed(1)} / {ps.load_ms.toFixed(1)} / {ps.forward_ms.toFixed(1)} ms
                      </td>
                      <td>
                        <span className={`badge ${ps.cache_hit ? 'badge-ok' : 'badge-warn'}`}>
                          {ps.cache_hit ? 'RAM HIT' : 'DISK LOAD'}
                        </span>
                      </td>
                      <td className="mono">
                        {ps.pred_area_pct}% · {ps.mean_prob.toFixed(4)}
                      </td>
                    </tr>
                  ));
                })}
              </tbody>
            </table>

            {result.classification.enabled && (
              <table className="data-table">
                <thead>
                  <tr>
                    <th>CLS Arm / Source</th>
                    <th>Model Registry Key</th>
                    <th>T* / Raw Logits</th>
                    <th>Binary Logit</th>
                    <th>Uncal / Cal Prob</th>
                    <th>Load / Forward (Cache)</th>
                  </tr>
                </thead>
                <tbody>
                  {ARM_ORDER.flatMap((armKey) =>
                    Object.entries(result.classification.arms[armKey] || {}).flatMap(([bb, clsRes]) =>
                      (clsRes.per_seed || []).map((ps) => (
                        <tr key={`${armKey}-${bb}-${ps.model_key}`}>
                          <td className="mono">
                            {armKey} · {ps.source}
                          </td>
                          <td className="mono">{ps.model_key}</td>
                          <td className="mono">
                            T*={ps.optimal_temperature.toFixed(3)} · [{ps.raw_logits[0].toFixed(2)},{' '}
                            {ps.raw_logits[1].toFixed(2)}]
                          </td>
                          <td className="mono">{ps.binary_logit.toFixed(4)}</td>
                          <td className="mono">
                            {(ps.uncalibrated_prob * 100).toFixed(2)}% → {(ps.calibrated_prob * 100).toFixed(2)}%
                          </td>
                          <td className="mono">
                            {ps.load_ms.toFixed(1)} / {ps.forward_ms.toFixed(1)} ms (
                            {ps.cache_hit ? 'HIT' : 'LOAD'})
                          </td>
                        </tr>
                      )),
                    ),
                  )}
                </tbody>
              </table>
            )}
          </div>
        </>
      )}
    </div>
  );
};
