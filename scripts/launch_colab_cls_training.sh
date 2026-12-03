#!/usr/bin/env bash
set -euo pipefail

# Retry Colab GPU allocation in order of speed: A100 -> G4 -> L4 -> T4
# Once allocated, uploads data, trains all 18 classification models with weights_only-safe
# best_model.pth checkpoints, syncs them to outputs/benchmark_runs/classification_checkpoints/,
# hot-reloads the running local FastAPI server (127.0.0.1:8100), and terminates Colab.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export COLAB_CLI_REQUEST_TIMEOUT="${COLAB_CLI_REQUEST_TIMEOUT:-300}"
SESSION="ov-cls-18"
ALLOCATED=""

mkdir -p /tmp/ov_colab
rm -f /tmp/ov_colab/*
tar -czf /tmp/ov_colab/codebase.tar.gz \
  src/ data/manifests/mmotu_split_seed42.csv data/manifests/mmotu_split_seed1337.csv \
  data/manifests/mmotu_split_seed2026.csv scripts/colab_train_classification_models.py
tar -czf /tmp/ov_colab/images.tar.gz data/raw/mmotu/images/
split -b 25M /tmp/ov_colab/images.tar.gz /tmp/ov_colab/img_chunk_
rm -f /tmp/ov_colab/images.tar.gz

for GPU in A100 G4 L4 T4; do
  echo "[launcher] Trying Colab --gpu $GPU (timeout=${COLAB_CLI_REQUEST_TIMEOUT}s)..."
  if colab new --gpu "$GPU" -s "$SESSION"; then
    ALLOCATED="$GPU"
    echo "[launcher] Allocated Colab $GPU session '$SESSION'."
    break
  fi
  echo "[launcher] Colab $GPU allocation did not succeed; trying next tier..."
done

if [[ -z "$ALLOCATED" ]]; then
  echo "[launcher] ERROR: Unable to allocate Colab A100/G4/L4/T4 right now." >&2
  exit 1
fi

trap 'echo "[launcher] Cleaning up Colab session $SESSION..."; colab stop -s "$SESSION" || true' EXIT

colab upload -s "$SESSION" /tmp/ov_colab/codebase.tar.gz /content/codebase.tar.gz
for chunk in /tmp/ov_colab/img_chunk_*; do
  colab upload -s "$SESSION" "$chunk" "/content/$(basename "$chunk")"
done

colab exec -s "$SESSION" --timeout 300 << 'PYEOF'
import os, glob, subprocess, shutil
os.chdir('/content')
if not os.path.exists('/content/data/raw/mmotu/images'):
    subprocess.run(['tar', '-xzf', '/content/codebase.tar.gz'], check=True)
    chunks = sorted(glob.glob('/content/img_chunk_*'))
    with open('/content/images.tar.gz', 'wb') as out:
        for c in chunks:
            with open(c, 'rb') as f:
                shutil.copyfileobj(f, out)
    subprocess.run(['tar', '-xzf', '/content/images.tar.gz'], check=True)
print('Verified extracted images:', len(os.listdir('/content/data/raw/mmotu/images')))
PYEOF

colab exec -s "$SESSION" --timeout 180 << 'PYEOF'
import subprocess
with open('/content/cls_benchmark.log', 'w') as logf:
    p = subprocess.Popen(
        ['python3', '-u', '/content/scripts/colab_train_classification_models.py',
         '--output-dir', '/content/classification_checkpoints'],
        stdout=logf, stderr=subprocess.STDOUT, start_new_session=True, cwd='/content'
    )
with open('/content/cls.pid', 'w') as f:
    f.write(str(p.pid))
print('Spawned background 18-run trainer PID:', p.pid)
PYEOF

echo "[launcher] Polling remote training progress every 60s..."
while true; do
  STATUS=$(colab exec -s "$SESSION" << 'PYEOF'
import os
with open('/content/cls.pid') as f:
    pid = int(f.read().strip())
alive = os.path.exists(f'/proc/{pid}')
done_flag = os.path.exists('/content/cls_arm_c_masked.tar.gz')
lines = open('/content/cls_benchmark.log').readlines() if os.path.exists('/content/cls_benchmark.log') else []
tail = lines[-1].strip() if lines else ''
print(f"ALIVE={alive} DONE={done_flag} LINES={len(lines)} TAIL={tail}")
PYEOF
)
  echo "[launcher] $STATUS"
  if echo "$STATUS" | grep -q "ALIVE=False"; then
    break
  fi
  sleep 60
done

mkdir -p "$ROOT_DIR/outputs/benchmark_runs/classification_checkpoints"
colab download -s "$SESSION" /content/cls_benchmark.log "$ROOT_DIR/outputs/benchmark_runs/classification_checkpoints/cls_benchmark.log"
colab download -s "$SESSION" /content/classification_checkpoints/classification_checkpoints_summary.json "$ROOT_DIR/outputs/benchmark_runs/classification_checkpoints/classification_checkpoints_summary.json"
for ARM in arm_a_raw arm_b_inpainted arm_c_masked; do
  colab download -s "$SESSION" "/content/cls_${ARM}.tar.gz" "/tmp/ov_colab/cls_${ARM}.tar.gz"
  tar -xzf "/tmp/ov_colab/cls_${ARM}.tar.gz" -C "$ROOT_DIR/outputs/benchmark_runs/classification_checkpoints"
done

curl -sf -X POST http://127.0.0.1:8100/api/models/refresh || true
echo "[launcher] Classification checkpoints synced and hot-reloaded into local backend!"
