#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
name=${1:-}
[[ "$name" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]] || {
  echo "Usage  ENDLESS_GPU_IDS=0,1,2,3 bash baseline/tmux-train.sh RUN_NAME [--checkpoint PATH]" >&2
  exit 2
}
shift
: "${ENDLESS_GPU_IDS:?Specify allocated GPUs}"
[[ -s "$root/runs/base-eval/validation.json" && -s "$root/preflight/pilot-resume.json" ]] || {
  echo "Complete the initial validation and the checkpoint/resume pilot first." >&2
  exit 1
}
tmux new-session -d -s "$name" -c "$root" -e "ENDLESS_GPU_IDS=$ENDLESS_GPU_IDS" \
  bash "$root/baseline/launch.sh" train "$name" "$@"
