#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
PYTHON="${PYTHON:-python}"
MODE=${RAIN_DIRECT_ENDPOINT_MODE:-qualification}

case "$MODE" in
  qualification)
    CONFIG="$ROOT/configs/foundir_rain_flux2_direct_endpoint_distillation_qualification_v1.json"
    LOG="$ROOT/logs/foundir_rain_flux2_direct_endpoint_distillation_qualification_v1.log"
    ;;
  formal)
    CONFIG="$ROOT/configs/foundir_rain_flux2_direct_endpoint_distillation_formal_v1.json"
    LOG="$ROOT/logs/foundir_rain_flux2_direct_endpoint_distillation_formal_v1.log"
    ;;
  *)
    echo "ERROR: RAIN_DIRECT_ENDPOINT_MODE must be qualification or formal" >&2
    exit 2
    ;;
esac

cd "$ROOT"
mkdir -p logs
if [[ -e "$LOG" ]]; then
  echo "ERROR: log already exists; inspect it before any rerun: $LOG" >&2
  exit 3
fi
# Capture the entire launcher, including GPU checks and preflight.  Previously
# the log was created only after the expensive preflight, so a detached tmux
# session could fail and disappear without leaving any diagnosable output.
exec > >(tee "$LOG") 2>&1
echo "FOUNDIR_RAIN_DIRECT_ENDPOINT_LAUNCH mode=$MODE utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
if [[ "${CUDA_VISIBLE_DEVICES:-}" != "0,1,2,3" && "${CUDA_VISIBLE_DEVICES:-}" != "0,1,2,3,4,5,6,7" ]]; then
  echo "ERROR: expose exactly GPUs 0-3 or 0-7" >&2
  exit 2
fi

GPU_COUNT=$("$PYTHON" - <<'PY'
import torch
names = [torch.cuda.get_device_properties(i).name for i in range(torch.cuda.device_count())]
if len(names) not in (4, 8):
    raise RuntimeError(f"requires four or eight visible GPUs, got {names}")
if len(set(names)) != 1 or not any(token in names[0] for token in ("H100", "H200")):
    raise RuntimeError(f"requires one homogeneous H100/H200 node, got {names}")
print(len(names))
PY
)
echo "FOUNDIR_RAIN_DIRECT_ENDPOINT_GPU_PASS count=$GPU_COUNT"

"$PYTHON" smoke/train_foundir_rain_flux2_direct_endpoint_distillation_v1_ddp.py \
  --config "$CONFIG" --preflight

echo "FOUNDIR_RAIN_DIRECT_ENDPOINT_START mode=$MODE utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
if [[ "$GPU_COUNT" == "8" ]]; then
  echo "PRELAUNCH_ESTIMATE qualification_wall_hours=0.15_to_0.60 qualification_gpu_hours=1.2_to_4.8 allocated_gpus=8 formal_estimate_deferred_until_qualification"
else
  echo "PRELAUNCH_ESTIMATE qualification_wall_hours=0.30_to_1.20 qualification_gpu_hours=1.2_to_4.8 allocated_gpus=4 formal_estimate_deferred_until_qualification"
fi
set +e
"$PYTHON" -m torch.distributed.run \
  --standalone \
  --nproc_per_node="$GPU_COUNT" \
  smoke/train_foundir_rain_flux2_direct_endpoint_distillation_v1_ddp.py \
  --config "$CONFIG"
status=$?
set -e
echo "FOUNDIR_RAIN_DIRECT_ENDPOINT_END status=$status mode=$MODE utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit "$status"
