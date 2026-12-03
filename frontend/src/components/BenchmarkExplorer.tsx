import React, { useEffect, useState } from 'react';
import { CheckCircle2, RefreshCw, Trash2 } from 'lucide-react';
import {
  activateModelSlot,
  evictModelCache,
  fetchBenchmarkSummary,
  fetchModels,
} from '../api';
import type { ModelDescriptor } from '../types';

export const BenchmarkExplorer: React.FC = () => {
  const [models, setModels] = useState<ModelDescriptor[]>([]);
  const [activeSlots, setActiveSlots] = useState<Record<string, string>>({});
  const [summary, setSummary] = useState<Record<string, any> | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadData = async (refresh = false) => {
    setLoading(true);
    try {
      const [mRes, bRes] = await Promise.all([fetchModels(refresh), fetchBenchmarkSummary()]);
      setModels(mRes.models);
      if (mRes.active_slots) setActiveSlots(mRes.active_slots);
      setSummary(bRes);
      setError(null);
      if (refresh) setStatusMsg(`Refreshed disk inventory: ${mRes.count} checkpoints available.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load model registry.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData(false);
  }, []);

  const handleActivateSlot = async (model: ModelDescriptor) => {
    const taskPrefix = model.task === 'segmentation' ? 'seg' : 'cls';
    const slot = `${taskPrefix}:${model.arm}`;
    setLoading(true);
    try {
      const res = await activateModelSlot(slot, model.key);
      setActiveSlots(res.active_slots);
      setStatusMsg(`Swapped active slot ${slot} -> ${model.key}`);
      await loadData(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to activate slot.');
      setLoading(false);
    }
  };

  const handleEvictCache = async () => {
    setLoading(true);
    try {
      const res = await evictModelCache();
      setStatusMsg(`Evicted ${res.evicted_count} cached model(s) from VPS RAM.`);
      await loadData(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to evict RAM cache.');
      setLoading(false);
    }
  };

  const segBoot: any[] = summary?.segmentation_benchmark?.pooled_bootstrap_results || [];
  const segTumour: any[] = summary?.segmentation_benchmark?.pooled_tumour_summary || [];
  const segNormal: any[] = summary?.segmentation_benchmark?.pooled_normal_summary || [];
  const hostedCls: any[] = summary?.classification_hosted_checkpoints || [];
  const clsBench: any[] = summary?.classification_frozen_benchmark || [];

  const formatCheckpointStats = (m: ModelDescriptor): string => {
    const mt = (m.metrics || {}) as Record<string, any>;
    const res = mt.resolution ? `${mt.resolution}px` : '';
    const ep = mt.best_epoch != null ? `ep ${mt.best_epoch}` : '';
    if (m.task === 'segmentation') {
      const valLoss = mt.best_val_loss != null ? `val_loss=${Number(mt.best_val_loss).toFixed(4)}` : '';
      return [res, ep, valLoss, mt.status].filter(Boolean).join(' · ') || '—';
    }
    const valAuc = mt.best_val_auroc != null ? `valAUC=${Number(mt.best_val_auroc).toFixed(4)}` : '';
    const testAuc = mt.test_auroc != null ? `testAUC=${Number(mt.test_auroc).toFixed(4)}` : '';
    const temp = mt.optimal_temperature != null ? `T*=${Number(mt.optimal_temperature).toFixed(2)}` : '';
    const gpu = mt.gpu_device ? `${mt.gpu_device}` : '';
    return [res, ep, valAuc, testAuc, temp, gpu].filter(Boolean).join(' · ') || '—';
  };

  return (
    <div>
      {error && <div className="error-box">{error}</div>}
      {statusMsg && (
        <div
          style={{
            marginBottom: 14,
            padding: '10px 14px',
            borderRadius: 8,
            background: 'rgba(16, 185, 129, 0.12)',
            border: '1px solid rgba(16, 185, 129, 0.35)',
            color: '#a7f3d0',
            fontSize: '0.84rem',
          }}
        >
          {statusMsg}
        </div>
      )}

      <div className="card">
        <div className="card-title">
          <span>Modular Hot-Swappable Model Slots &amp; Checkpoints ({models.length} ready)</span>
          <div style={{ display: 'flex', gap: 8 }}>
            <button type="button" className="btn btn-secondary" onClick={handleEvictCache} disabled={loading}>
              <Trash2 size={14} /> Evict RAM Cache
            </button>
            <button type="button" className="btn btn-secondary" onClick={() => loadData(true)} disabled={loading}>
              <RefreshCw size={14} /> Refresh Disk Inventory
            </button>
          </div>
        </div>

        <div style={{ fontSize: '0.8rem', color: 'var(--muted)', marginBottom: 12 }}>
          Drop new Colab/Kaggle checkpoints under{' '}
          <code>outputs/benchmark_runs/classification_checkpoints/&lt;arm&gt;_&lt;backbone&gt;_seed&lt;seed&gt;/best_model.pth</code>{' '}
          (with <code>metrics.json</code>) or register custom weights in <code>configs/serving_models.json</code>, then click{' '}
          <strong>Refresh Disk Inventory</strong> to hot-swap with zero server restart.
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, minmax(0, 1fr))', gap: 8, marginBottom: 14 }}>
          {Object.entries(activeSlots).map(([slot, key]) => (
            <div
              key={slot}
              style={{
                background: 'var(--panel-alt)',
                border: '1px solid var(--border)',
                borderRadius: 6,
                padding: '8px 10px',
                fontSize: '0.77rem',
              }}
            >
              <div style={{ color: 'var(--muted)' }}>{slot}</div>
              <div className="mono" style={{ fontWeight: 600, color: key === 'auto' ? 'var(--amber)' : 'var(--accent)' }}>
                {key}
              </div>
            </div>
          ))}
        </div>

        <table className="data-table">
          <thead>
            <tr>
              <th>Registry Key</th>
              <th>Task / Arm</th>
              <th>Backbone / Seed</th>
              <th>Checkpoint File &amp; Size</th>
              <th>Training &amp; Calibration Metrics</th>
              <th>Source</th>
              <th>RAM</th>
              <th>Action</th>
            </tr>
          </thead>
          <tbody>
            {models.map((m) => (
              <tr key={m.key}>
                <td className="mono">{m.key}</td>
                <td className="mono">
                  {m.task} · {m.arm}
                </td>
                <td className="mono">
                  {m.backbone} (s{m.seed})
                </td>
                <td className="mono">
                  {m.checkpoint_relpath} · {m.size_mb.toFixed(1)} MB
                </td>
                <td className="mono" style={{ fontSize: '0.73rem' }}>
                  {formatCheckpointStats(m)}
                </td>
                <td className="mono">{m.source}</td>
                <td>
                  <span className={`badge ${m.loaded_in_ram ? 'badge-ok' : 'badge-info'}`}>
                    {m.loaded_in_ram ? 'CACHED IN RAM' : 'ON DISK'}
                  </span>
                </td>
                <td>
                  {m.is_active_slot ? (
                    <span className="badge badge-ok" style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                      <CheckCircle2 size={12} /> Active Slot
                    </span>
                  ) : (
                    <button
                      type="button"
                      className="btn btn-secondary"
                      style={{ padding: '4px 9px', fontSize: '0.75rem' }}
                      disabled={loading}
                      onClick={() => handleActivateSlot(m)}
                    >
                      Set Active
                    </button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {segTumour.length > 0 && (
        <div className="card">
          <div className="card-title">
            Pooled 3-Seed Segmentation Performance Summary (Tumour N = 382, Normal Ovary N = 87)
          </div>
          <table className="data-table" style={{ marginBottom: segNormal.length > 0 ? 14 : 0 }}>
            <thead>
              <tr>
                <th>Arm</th>
                <th>Tumour DSC (Mean ± SD)</th>
                <th>IoU Mean</th>
                <th>Boundary IoU</th>
                <th>In-Caliper LPR (N=193)</th>
              </tr>
            </thead>
            <tbody>
              {segTumour.map((r, i) => (
                <tr key={i}>
                  <td>{r.arm}</td>
                  <td className="mono">
                    {Number(r.dsc_mean).toFixed(4)} ± {Number(r.dsc_sd).toFixed(4)}
                  </td>
                  <td className="mono">{Number(r.iou_mean).toFixed(4)}</td>
                  <td className="mono">{Number(r.biou_mean).toFixed(4)}</td>
                  <td className="mono">
                    {Number(r.lpr_mean).toFixed(4)} ± {Number(r.lpr_sd).toFixed(4)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>

          {segNormal.length > 0 && (
            <table className="data-table">
              <thead>
                <tr>
                  <th>Arm</th>
                  <th>Clean Rejection (N=87)</th>
                  <th>Intra-Ovary FPR (Mean ± SD)</th>
                  <th>Extra-Ovary FPR Mean</th>
                </tr>
              </thead>
              <tbody>
                {segNormal.map((r, i) => (
                  <tr key={i}>
                    <td>{r.arm}</td>
                    <td className="mono">
                      {(Number(r.clean_rejection_rate) * 100).toFixed(2)}% ({r.clean_rejection_count}/{r.n_normal_scans})
                    </td>
                    <td className="mono">
                      {(Number(r.intra_ovary_fpr_mean) * 100).toFixed(2)}% ± {(Number(r.intra_ovary_fpr_sd) * 100).toFixed(2)}%
                    </td>
                    <td className="mono">{(Number(r.extra_ovary_fpr_mean) * 100).toFixed(3)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      )}

      {hostedCls.length > 0 && (
        <div className="card">
          <div className="card-title">
            Hosted Live Classification Checkpoints (Kaggle 2× T4 · {hostedCls.length} Models)
          </div>
          <table className="data-table">
            <thead>
              <tr>
                <th>Arm</th>
                <th>Backbone</th>
                <th>Seed</th>
                <th>Best Ep</th>
                <th>T*</th>
                <th>Val AUROC</th>
                <th>Test AUROC</th>
                <th>Uncal / Cal ECE</th>
                <th>Cal Brier</th>
                <th>Train Time (GPU)</th>
              </tr>
            </thead>
            <tbody>
              {hostedCls.map((r, i) => (
                <tr key={i}>
                  <td className="mono">{r.arm}</td>
                  <td className="mono">{r.backbone}</td>
                  <td className="mono">{r.seed}</td>
                  <td className="mono">{r.best_epoch}</td>
                  <td className="mono">{Number(r.optimal_temperature).toFixed(3)}</td>
                  <td className="mono">{Number(r.best_val_auroc).toFixed(4)}</td>
                  <td className="mono">{Number(r.test_auroc).toFixed(4)}</td>
                  <td className="mono">
                    {Number(r.test_ece_uncalibrated).toFixed(4)} → {Number(r.test_ece_calibrated).toFixed(4)}
                  </td>
                  <td className="mono">{Number(r.test_brier_calibrated).toFixed(4)}</td>
                  <td className="mono">
                    {Number(r.training_time_seconds).toFixed(1)}s ({r.gpu_device || 'GPU'})
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {segBoot.length > 0 && (
        <div className="card">
          <div className="card-title">
            Pooled 3-Seed Segmentation Paired Cluster BCa Bootstrap (K = 454 Clusters, B = 2,000)
          </div>
          <table className="data-table">
            <thead>
              <tr>
                <th>Comparison</th>
                <th>Metric</th>
                <th>Cohort</th>
                <th>Delta Mean</th>
                <th>95% BCa CI</th>
                <th>p (unadj.)</th>
              </tr>
            </thead>
            <tbody>
              {segBoot.map((r, i) => (
                <tr key={i}>
                  <td>{r.comparison}</td>
                  <td className="mono">{r.metric}</td>
                  <td>{r.cohort}</td>
                  <td className="mono">{Number(r.delta_mean).toFixed(4)}</td>
                  <td className="mono">
                    [{Number(r.ci_lower_bca).toFixed(4)}, {Number(r.ci_upper_bca).toFixed(4)}]
                  </td>
                  <td className="mono">{Number(r.p_value).toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {clsBench.length > 0 && (
        <div className="card">
          <div className="card-title">18-Run Full-Cohort Classification Benchmark Results</div>
          <table className="data-table">
            <thead>
              <tr>
                <th>Arm</th>
                <th>Backbone</th>
                <th>Seed</th>
                <th>Best Ep</th>
                <th>T*</th>
                <th>Test AUROC</th>
                <th>Cal ECE</th>
                <th>Cal Brier</th>
              </tr>
            </thead>
            <tbody>
              {clsBench.map((r, i) => (
                <tr key={i}>
                  <td className="mono">{r.arm}</td>
                  <td className="mono">{r.backbone}</td>
                  <td className="mono">{r.seed}</td>
                  <td className="mono">{r.best_epoch}</td>
                  <td className="mono">{Number(r.optimal_temperature).toFixed(2)}</td>
                  <td className="mono">{Number(r.test_auroc).toFixed(4)}</td>
                  <td className="mono">{Number(r.test_ece_calibrated).toFixed(4)}</td>
                  <td className="mono">{Number(r.test_brier_calibrated).toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
};
