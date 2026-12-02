#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
PYTHON="${PYTHON:-python}"
MODE=${RAIN_FLUX_MODE:-qualification}

case "$MODE" in
  qualification)
    CONFIG="$ROOT/configs/foundir_rain_flux2_degraded_anchor_qualification_v1.json"
    LOG="$ROOT/logs/foundir_rain_flux2_degraded_anchor_qualification_v1.log"
    ;;
  formal)
    CONFIG="$ROOT/configs/foundir_rain_flux2_degraded_anchor_formal_v1.json"
    LOG="$ROOT/logs/foundir_rain_flux2_degraded_anchor_formal_v1.log"
    ;;
  *)
    echo "ERROR: RAIN_FLUX_MODE must be qualification or formal" >&2
    exit 2
    ;;
esac

cd "$ROOT"
mkdir -p logs

if [[ "${CUDA_VISIBLE_DEVICES:-}" != "0,1,2,3,4,5,6,7" ]]; then
  echo "ERROR: expose exactly GPUs 0-7" >&2
  exit 2
fi

echo "FOUNDIR_RAIN_DEGRADED_ANCHOR_START mode=$MODE utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$LOG"

# Fail before the expensive full-data preflight if the container runtime did
# not actually assign all eight requested accelerators.  Setting
# CUDA_VISIBLE_DEVICES cannot expose devices absent from the pod allocation.
set +e
"$PYTHON" - <<'PY' 2>&1 | tee -a "$LOG"
import torch

count = torch.cuda.device_count()
names = [torch.cuda.get_device_name(index) for index in range(count)]
if count != 8:
    raise RuntimeError(f"Rain gate requires 8 visible GPUs, got {count}: {names}")
if len(set(names)) != 1 or not any(kind in names[0] for kind in ("H100", "H200")):
    raise RuntimeError(f"Rain gate requires 8 homogeneous H100/H200 GPUs, got: {names}")
print(f"RAIN_FLUX_GPU_PREFLIGHT_PASS count={count} model={names[0]}", flush=True)
PY
gpu_status=${PIPESTATUS[0]}
set -e
if [[ $gpu_status -ne 0 ]]; then
  echo "FOUNDIR_RAIN_DEGRADED_ANCHOR_END mode=$MODE status=$gpu_status utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$LOG"
  exit "$gpu_status"
fi

"$PYTHON" -m py_compile smoke/train_foundir_blur_only_flux2_overfit_ddp.py
"$PYTHON" smoke/train_foundir_blur_only_flux2_overfit_ddp.py --config "$CONFIG" --preflight \
  2>&1 | tee -a "$LOG"

set +e
"$PYTHON" -m torch.distributed.run --standalone --nproc_per_node=8 \
  smoke/train_foundir_blur_only_flux2_overfit_ddp.py --config "$CONFIG" \
  2>&1 | tee -a "$LOG"
status=${PIPESTATUS[0]}
set -e

echo "FOUNDIR_RAIN_DEGRADED_ANCHOR_END mode=$MODE status=$status utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$LOG"
exit "$status"
