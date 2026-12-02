#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
PYTHON="${PYTHON:-python}"
CONFIG="$ROOT/configs/foundir_rain_flux2_endpoint_schedule_v1.json"
LOG="$ROOT/logs/foundir_rain_flux2_endpoint_schedule_v1.log"

cd "$ROOT"
mkdir -p logs
if [[ "${CUDA_VISIBLE_DEVICES:-}" != "0,1,2,3,4,5,6,7" ]]; then
  echo "ERROR: expose exactly GPUs 0-7" >&2
  exit 2
fi

echo "FOUNDIR_RAIN_ENDPOINT_SCHEDULE_START utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$LOG"
"$PYTHON" -m py_compile smoke/evaluate_foundir_rain_flux2_endpoint_schedule_v1_ddp.py
"$PYTHON" - <<'PY' 2>&1 | tee -a "$LOG"
import torch
count = torch.cuda.device_count()
names = [torch.cuda.get_device_name(index) for index in range(count)]
if count != 8 or len(set(names)) != 1 or not any(kind in names[0] for kind in ("H100", "H200")):
    raise RuntimeError(f"requires eight homogeneous H100/H200 GPUs, got {names}")
print(f"FOUNDIR_RAIN_ENDPOINT_GPU_PREFLIGHT_PASS count={count} model={names[0]}", flush=True)
PY

set +e
"$PYTHON" -m torch.distributed.run --standalone --nproc_per_node=8 \
  smoke/evaluate_foundir_rain_flux2_endpoint_schedule_v1_ddp.py --config "$CONFIG" \
  2>&1 | tee -a "$LOG"
status=${PIPESTATUS[0]}
set -e
echo "FOUNDIR_RAIN_ENDPOINT_SCHEDULE_END status=$status utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$LOG"
exit "$status"
