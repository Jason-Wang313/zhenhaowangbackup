#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
PYTHON="${PYTHON:-python}"
LOG="$ROOT/logs/qwen3_fp8_prompt_dequant_smoke_v1.log"

cd "$ROOT"
mkdir -p logs checkpoints

if [[ "${CUDA_VISIBLE_DEVICES:-}" != "0" ]]; then
  echo "ERROR: expose exactly GPU 0" >&2
  exit 2
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export QWEN3_MODEL_PATH="$ROOT/models/qwen3-4b-fp8"
export PYTHONPATH="$ROOT/third_party/flux2/src${PYTHONPATH:+:$PYTHONPATH}"

echo "QWEN3_PROMPT_DEQUANT_START utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee "$LOG"
set +e
"$PYTHON" -u smoke/smoke_qwen3_fp8_prompt_v1.py 2>&1 | tee -a "$LOG"
status=${PIPESTATUS[0]}
set -e
echo "QWEN3_PROMPT_DEQUANT_END status=$status utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$LOG"
exit "$status"
