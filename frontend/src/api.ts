import { API_BASE_URL } from './config';
import type {
  HealthResponse,
  InferenceHistoryRecord,
  InferenceResponse,
  LogContentResponse,
  LogFileEntry,
  ModelDescriptor,
  SampleScanItem,
} from './types';

async function parseJsonOrThrow<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detailMsg = `HTTP ${res.status} (${res.statusText})`;
    try {
      const payload = await res.json();
      if (typeof payload?.detail === 'string') {
        detailMsg = payload.detail;
      } else if (typeof payload?.detail?.error === 'string') {
        detailMsg = `${payload.detail.code || 'ERROR'}: ${payload.detail.error}`;
      } else if (typeof payload?.error === 'string') {
        detailMsg = payload.error;
      }
    } catch {
      // ignore non-json error body
    }
    throw new Error(detailMsg);
  }
  return (await res.json()) as T;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE_URL}/api/health`, { cache: 'no-store' });
  return parseJsonOrThrow<HealthResponse>(res);
}

export async function fetchModels(
  refresh = false,
): Promise<{ count: number; active_slots?: Record<string, string>; models: ModelDescriptor[] }> {
  const url = `${API_BASE_URL}/api/models${refresh ? '?refresh=true' : ''}`;
  const res = await fetch(url, { cache: 'no-store' });
  return parseJsonOrThrow<{ count: number; active_slots?: Record<string, string>; models: ModelDescriptor[] }>(res);
}

export async function activateModelSlot(
  slot: string,
  modelKey: string,
): Promise<{ status: string; active_slots: Record<string, string> }> {
  const res = await fetch(`${API_BASE_URL}/api/models/activate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ slot, model_key: modelKey }),
    cache: 'no-store',
  });
  return parseJsonOrThrow<{ status: string; active_slots: Record<string, string> }>(res);
}

export async function evictModelCache(): Promise<{ status: string; evicted_count: number }> {
  const res = await fetch(`${API_BASE_URL}/api/models/evict`, {
    method: 'POST',
    cache: 'no-store',
  });
  return parseJsonOrThrow<{ status: string; evicted_count: number }>(res);
}

export async function fetchSampleScans(limit = 50): Promise<{ total_test_scans: number; samples: SampleScanItem[] }> {
  const res = await fetch(`${API_BASE_URL}/api/sample-scans?limit=${limit}`, { cache: 'no-store' });
  return parseJsonOrThrow<{ total_test_scans: number; samples: SampleScanItem[] }>(res);
}

export async function runImageInference(params: {
  file: File;
  segSeed: string;
  includeClassification: boolean;
  clsBackbone: string;
  clsSeed: string;
}): Promise<InferenceResponse> {
  const form = new FormData();
  form.append('file', params.file);
  form.append('seg_seed', params.segSeed);
  form.append('include_classification', String(params.includeClassification));
  form.append('cls_backbone', params.clsBackbone);
  form.append('cls_seed', params.clsSeed);

  const res = await fetch(`${API_BASE_URL}/api/infer`, {
    method: 'POST',
    body: form,
    cache: 'no-store',
  });
  return parseJsonOrThrow<InferenceResponse>(res);
}

export async function runSampleInference(params: {
  imageId: string;
  segSeed: string;
  includeClassification: boolean;
  clsBackbone: string;
  clsSeed: string;
}): Promise<InferenceResponse> {
  const qs = new URLSearchParams({
    seg_seed: params.segSeed,
    include_classification: String(params.includeClassification),
    cls_backbone: params.clsBackbone,
    cls_seed: params.clsSeed,
  });
  const res = await fetch(`${API_BASE_URL}/api/infer-sample/${encodeURIComponent(params.imageId)}?${qs.toString()}`, {
    method: 'POST',
    cache: 'no-store',
  });
  return parseJsonOrThrow<InferenceResponse>(res);
}

export async function fetchLogFiles(): Promise<{ count: number; files: LogFileEntry[] }> {
  const res = await fetch(`${API_BASE_URL}/api/logs/files`, { cache: 'no-store' });
  return parseJsonOrThrow<{ count: number; files: LogFileEntry[] }>(res);
}

export async function fetchLogContent(logId: string, tailLines = 300): Promise<LogContentResponse> {
  const qs = new URLSearchParams({ log_id: logId, tail_lines: String(tailLines) });
  const res = await fetch(`${API_BASE_URL}/api/logs/content?${qs.toString()}`, { cache: 'no-store' });
  return parseJsonOrThrow<LogContentResponse>(res);
}

export async function fetchInferenceHistory(): Promise<{ count: number; history: InferenceHistoryRecord[] }> {
  const res = await fetch(`${API_BASE_URL}/api/logs/inference-history`, { cache: 'no-store' });
  return parseJsonOrThrow<{ count: number; history: InferenceHistoryRecord[] }>(res);
}

export async function fetchBenchmarkSummary(): Promise<Record<string, unknown>> {
  const res = await fetch(`${API_BASE_URL}/api/benchmark-summary`, { cache: 'no-store' });
  return parseJsonOrThrow<Record<string, unknown>>(res);
}
