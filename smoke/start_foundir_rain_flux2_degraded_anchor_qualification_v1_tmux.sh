#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "$ROOT/smoke/tmux_launcher_lib.sh"
TMUX_BIN_PATH=$(select_tmux_binary)
TMUX_SERVER_LABEL=zhenhaowang_jobs
SESSION=foundir_rain_flux2_anchor_qual_v1

cd "$ROOT"
if [[ -e logs/foundir_rain_flux2_degraded_anchor_qualification_v1.log ]]; then
  echo "ERROR: qualification log already exists; preserve it before retry" >&2
  exit 2
fi
if [[ -e checkpoints/foundir_rain_flux2_degraded_anchor_qualification_v1 ]]; then
  echo "ERROR: qualification output already exists; preserve it before retry" >&2
  exit 2
fi
if tmux_job_server has-session -t "$SESSION" 2>/dev/null; then
  echo "ERROR: tmux session already exists: $SESSION" >&2
  exit 2
fi

printf -v LAUNCH_COMMAND '%q ' env CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  RAIN_FLUX_MODE=qualification bash "$ROOT/smoke/run_foundir_rain_flux2_degraded_anchor_v1_8gpu.sh"
tmux_job_server new-session -d -s "$SESSION" "$LAUNCH_COMMAND"

echo "RAIN_FLUX_QUALIFICATION_TMUX_STARTED session=$SESSION"
