#!/usr/bin/env bash
set -euo pipefail

# Download completed Kaggle 18-run classification checkpoints into
# outputs/benchmark_runs/classification_checkpoints/ and hot-reload the local API server.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KERNEL_ID="${KAGGLE_KERNEL_ID:-tanishaqbansal/ovaryvision-classification-18-run-t4x2}"
OUT_DIR="$ROOT_DIR/outputs/benchmark_runs/classification_checkpoints"
API_URL="${OVARYVISION_API_URL:-http://127.0.0.1:8100}"

STATUS_LINE="$(kaggle kernels status "$KERNEL_ID")"
echo "[kaggle-sync] $STATUS_LINE"
if ! echo "$STATUS_LINE" | grep -q "COMPLETE"; then
  echo "[kaggle-sync] Kernel has not reached COMPLETE state yet; exiting without partial download." >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
echo "[kaggle-sync] Downloading outputs for $KERNEL_ID -> $OUT_DIR ..."
kaggle kernels output "$KERNEL_ID" -p "$OUT_DIR" -o --page-size 200

echo "[kaggle-sync] Verifying weights_only=True compatibility across downloaded checkpoints..."
"$ROOT_DIR/.venv/bin/python" - << PYEOF
import json
from pathlib import Path
import torch

out_dir = Path("$OUT_DIR")
pths = sorted(out_dir.glob("*/best_model.pth"))
print(f"Found {len(pths)} best_model.pth checkpoints:")
for p in pths:
    sd = torch.load(p, map_location="cpu", weights_only=True)
    m = json.loads((p.parent / "metrics.json").read_text())
    print(f"  OK {p.parent.name:38s} | keys={len(sd)} | val_auc={m.get('best_val_auroc')} | test_auc={m.get('test_auroc')} | T*={m.get('optimal_temperature')}")
if len(pths) < 18:
    raise SystemExit(f"Expected 18 checkpoints, found {len(pths)}")
PYEOF

if curl -sf "$API_URL/api/health" >/dev/null 2>&1; then
  echo "[kaggle-sync] Refreshing live backend model registry at $API_URL..."
  curl -sf -X POST "$API_URL/api/models/refresh"
  echo ""
else
  echo "[kaggle-sync] Local backend not reachable at $API_URL; checkpoints are staged on disk."
fi
