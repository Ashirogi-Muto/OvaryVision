import React, { useEffect, useState } from 'react';
import { Activity, AlertTriangle, Database, Microscope, Terminal } from 'lucide-react';
import { fetchHealth } from './api';
import { BenchmarkExplorer } from './components/BenchmarkExplorer';
import { InferenceStudio } from './components/InferenceStudio';
import { LogViewer } from './components/LogViewer';
import { CLINICAL_DISCLAIMER } from './config';
import type { HealthResponse } from './types';

type ActiveTab = 'studio' | 'logs' | 'benchmarks';

export const App: React.FC = () => {
  const [tab, setTab] = useState<ActiveTab>('studio');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthErr, setHealthErr] = useState<string | null>(null);
  const [refreshSignal, setRefreshSignal] = useState<number>(0);

  const pollHealth = async () => {
    try {
      const h = await fetchHealth();
      setHealth(h);
      setHealthErr(null);
    } catch (err) {
      setHealthErr(err instanceof Error ? err.message : 'Backend unreachable');
    }
  };

  useEffect(() => {
    pollHealth();
    const id = window.setInterval(pollHealth, 8000);
    return () => window.clearInterval(id);
  }, []);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div>
          <h1 className="brand-title">
            <Activity size={22} style={{ color: 'var(--accent)' }} />
            OvaryVision · Local 3-Arm Ultrasound Benchmark Studio
          </h1>
          <p className="brand-subtitle">
            Arm A (Raw) vs. Arm B (Harmonic Telea Inpainting) vs. Arm C (Zero-Masking) · Local VPS Inference Engine
          </p>
        </div>

        <div className="health-pill">
          <span className={`dot ${health && !healthErr ? 'ok' : 'err'}`} />
          {health && !healthErr ? (
            <span>
              {health.bind} · {health.device} · PyTorch {health.torch_version} ·{' '}
              {health.segmentation_models_available} seg + {health.classification_models_available} cls (
              {health.models_loaded_in_ram}/{health.max_cached_models} RAM) · {health.heldout_test_samples} test scans
            </span>
          ) : (
            <span>Backend Disconnected ({healthErr || 'connecting...'})</span>
          )}
        </div>
      </header>

      <div className="disclaimer-banner">
        <AlertTriangle size={16} />
        <span>{CLINICAL_DISCLAIMER}</span>
      </div>

      <nav className="tabs" aria-label="Workspace navigation">
        <button
          type="button"
          className={`tab-btn ${tab === 'studio' ? 'active' : ''}`}
          onClick={() => setTab('studio')}
        >
          <Microscope size={16} /> Inference Studio
        </button>
        <button
          type="button"
          className={`tab-btn ${tab === 'logs' ? 'active' : ''}`}
          onClick={() => setTab('logs')}
        >
          <Terminal size={16} /> Model Logs &amp; Traces
        </button>
        <button
          type="button"
          className={`tab-btn ${tab === 'benchmarks' ? 'active' : ''}`}
          onClick={() => setTab('benchmarks')}
        >
          <Database size={16} /> Model Registry &amp; Benchmarks
        </button>
      </nav>

      {tab === 'studio' && (
        <InferenceStudio
          onInferenceComplete={() => {
            setRefreshSignal((n) => n + 1);
            pollHealth();
          }}
        />
      )}
      {tab === 'logs' && <LogViewer refreshSignal={refreshSignal} />}
      {tab === 'benchmarks' && <BenchmarkExplorer />}
    </div>
  );
};

export default App;
