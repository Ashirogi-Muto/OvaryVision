import React, { useEffect, useState } from 'react';
import { RefreshCw, Search, Terminal } from 'lucide-react';
import { fetchInferenceHistory, fetchLogContent, fetchLogFiles } from '../api';
import { LOG_POLL_INTERVAL_MS } from '../config';
import type { InferenceHistoryRecord, LogFileEntry } from '../types';

export const LogViewer: React.FC<{ refreshSignal: number }> = ({ refreshSignal }) => {
  const [logFiles, setLogFiles] = useState<LogFileEntry[]>([]);
  const [selectedLogId, setSelectedLogId] = useState<string>('logs/api_inference.log');
  const [logLines, setLogLines] = useState<string[]>([]);
  const [totalLines, setTotalLines] = useState<number>(0);
  const [history, setHistory] = useState<InferenceHistoryRecord[]>([]);
  const [expandedReqId, setExpandedReqId] = useState<string | null>(null);
  const [searchTerm, setSearchTerm] = useState<string>('');
  const [severityFilter, setSeverityFilter] = useState<string>('ALL');
  const [autoRefresh, setAutoRefresh] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const loadFilesAndHistory = async () => {
    try {
      const [filesRes, histRes] = await Promise.all([fetchLogFiles(), fetchInferenceHistory()]);
      setLogFiles(filesRes.files);
      setHistory(histRes.history);
      if (filesRes.files.length > 0 && !filesRes.files.some((f) => f.id === selectedLogId)) {
        setSelectedLogId(filesRes.files[0].id);
      }
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load log files.');
    }
  };

  const loadContent = async (logId: string) => {
    if (!logId) return;
    try {
      const content = await fetchLogContent(logId, 400);
      setLogLines(content.lines);
      setTotalLines(content.total_lines);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to read log content.');
    }
  };

  useEffect(() => {
    loadFilesAndHistory();
  }, [refreshSignal]);

  useEffect(() => {
    loadContent(selectedLogId);
  }, [selectedLogId, refreshSignal]);

  useEffect(() => {
    if (!autoRefresh) return;
    const timer = window.setInterval(() => {
      loadFilesAndHistory();
      loadContent(selectedLogId);
    }, LOG_POLL_INTERVAL_MS);
    return () => window.clearInterval(timer);
  }, [autoRefresh, selectedLogId]);

  const filteredLines = logLines.filter((line) => {
    if (severityFilter !== 'ALL' && !line.toUpperCase().includes(severityFilter)) {
      return false;
    }
    if (searchTerm.trim() && !line.toLowerCase().includes(searchTerm.toLowerCase())) {
      return false;
    }
    return true;
  });

  return (
    <div>
      {error && <div className="error-box">{error}</div>}

      <div className="card">
        <div className="card-title">
          <span>Recent Inference Runs &amp; Per-Stage Latency Traces ({history.length})</span>
          <button type="button" className="btn btn-secondary" onClick={loadFilesAndHistory}>
            <RefreshCw size={14} /> Refresh
          </button>
        </div>
        {history.length === 0 ? (
          <div style={{ color: 'var(--muted)', fontSize: '0.84rem' }}>
            No inference requests recorded in this server session yet. Submit an ultrasound image in the Inference Studio tab.
          </div>
        ) : (
          <table className="data-table">
            <thead>
              <tr>
                <th>Timestamp</th>
                <th>Image</th>
                <th>Dimensions</th>
                <th>Seg / Cls Config</th>
                <th>Caliper QC</th>
                <th>Areas (A / B / C)</th>
                <th>DSC (C vs B)</th>
                <th>Duration</th>
                <th>Trace</th>
              </tr>
            </thead>
            <tbody>
              {history.map((rec) => (
                <React.Fragment key={rec.request_id}>
                  <tr>
                    <td className="mono">{rec.timestamp_utc}</td>
                    <td className="mono">{rec.filename}</td>
                    <td className="mono">{rec.dimensions}</td>
                    <td className="mono">
                      seg:{rec.seg_seed_mode} · {rec.cls_backbone}({rec.cls_seed_mode})
                    </td>
                    <td className="mono">
                      {rec.caliper_pixels}px ({rec.qc_status})
                    </td>
                    <td className="mono">
                      {rec.arm_a_area_pct}% / {rec.arm_b_area_pct}% / {rec.arm_c_area_pct}%
                    </td>
                    <td className="mono">{rec.dsc_c_vs_b.toFixed(4)}</td>
                    <td className="mono">{rec.total_duration_ms.toFixed(0)} ms</td>
                    <td>
                      <button
                        type="button"
                        className="btn btn-secondary"
                        style={{ padding: '4px 9px', fontSize: '0.75rem' }}
                        onClick={() =>
                          setExpandedReqId(expandedReqId === rec.request_id ? null : rec.request_id)
                        }
                      >
                        {expandedReqId === rec.request_id ? 'Hide' : `Inspect (${rec.trace_count})`}
                      </button>
                    </td>
                  </tr>
                  {expandedReqId === rec.request_id && (
                    <tr>
                      <td colSpan={9}>
                        <div className="log-terminal" style={{ maxHeight: 220 }}>
                          {rec.trace_logs.map((t, i) => (
                            <div key={`${rec.request_id}-${i}`} className="log-line">
                              <span style={{ color: 'var(--accent)' }}>[{t.stage}]</span>{' '}
                              <span style={{ color: 'var(--emerald)' }}>({t.duration_ms.toFixed(1)} ms)</span>{' '}
                              <span>{t.detail}</span>
                            </div>
                          ))}
                        </div>
                      </td>
                    </tr>
                  )}
                </React.Fragment>
              ))}
            </tbody>
          </table>
        )}
      </div>

      <div className="card">
        <div className="card-title">
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
            <Terminal size={16} /> Server, Training &amp; Pipeline Log Stream
          </span>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: '0.8rem', color: 'var(--muted)' }}>
              <input
                type="checkbox"
                checked={autoRefresh}
                onChange={(e) => setAutoRefresh(e.target.checked)}
              />
              Live tail (3s)
            </label>
            <button type="button" className="btn btn-secondary" onClick={() => loadContent(selectedLogId)}>
              <RefreshCw size={14} /> Reload
            </button>
          </div>
        </div>

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, marginBottom: 12 }}>
          <label className="field" style={{ minWidth: 260 }}>
            Allow-Listed Log File
            <select value={selectedLogId} onChange={(e) => setSelectedLogId(e.target.value)}>
              {logFiles.map((f) => (
                <option key={f.id} value={f.id}>
                  {f.id} ({(f.size_bytes / 1024).toFixed(1)} KB)
                </option>
              ))}
            </select>
          </label>

          <label className="field" style={{ minWidth: 140 }}>
            Severity Filter
            <select value={severityFilter} onChange={(e) => setSeverityFilter(e.target.value)}>
              <option value="ALL">ALL LEVELS</option>
              <option value="INFO">INFO</option>
              <option value="WARNING">WARNING</option>
              <option value="ERROR">ERROR</option>
            </select>
          </label>

          <label className="field" style={{ flex: 1, minWidth: 220 }}>
            Search Log Text
            <div style={{ position: 'relative', display: 'flex', alignItems: 'center' }}>
              <Search size={14} style={{ position: 'absolute', left: 9, color: 'var(--muted)' }} />
              <input
                type="text"
                value={searchTerm}
                placeholder="Filter by req ID, epoch, arm, checkpoint..."
                style={{ width: '100%', paddingLeft: 28 }}
                onChange={(e) => setSearchTerm(e.target.value)}
              />
            </div>
          </label>
        </div>

        <div style={{ fontSize: '0.76rem', color: 'var(--muted)', marginBottom: 8 }}>
          Showing {filteredLines.length} of {totalLines} total lines from <code>{selectedLogId}</code>
        </div>

        <div className="log-terminal">
          {filteredLines.length === 0 ? (
            <div style={{ color: 'var(--muted)' }}>No matching log lines.</div>
          ) : (
            filteredLines.map((line, i) => {
              const upper = line.toUpperCase();
              const cls = upper.includes('ERROR') || upper.includes('FAIL')
                ? 'log-line err'
                : upper.includes('WARN')
                  ? 'log-line warn'
                  : 'log-line';
              return (
                <div key={i} className={cls}>
                  {line}
                </div>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
};
