export const API_BASE_URL: string =
  (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/+$/, '') || '';

export const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
export const LOG_POLL_INTERVAL_MS = 3000;

export const ARM_ORDER = ['arm_a_raw', 'arm_b_inpainted', 'arm_c_masked'] as const;

export const CLINICAL_DISCLAIMER =
  'Research Benchmark & Decision-Support Interface Only — Predictions reflect offline MMOTU academic weights and must not be used as a standalone clinical diagnosis.';
