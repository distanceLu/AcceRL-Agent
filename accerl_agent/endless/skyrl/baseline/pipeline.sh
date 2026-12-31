#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
umask 077
export ENDLESS_GPU_IDS=0,1,2,3
export HF_HOME="$root/runtime/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export PYTHONPATH="$root/baseline:$root/endless-terminals" PYTHONDONTWRITEBYTECODE=1
export ENDLESS_MODEL_PATH=${ENDLESS_MODEL_PATH:-/mnt/data/lcx4/SNR-GOPD/assets/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28}
exec > >(tee -a "$root/preflight/pipeline.log") 2>&1
exec 8>"$root/preflight/pipeline.lock"
flock -n 8

report() {
  printf '%s %s\n' "$(date --iso-8601=seconds)" "$*"
}

if [[ ! -s preflight/container-smoke.json ]]; then
  report "Waiting for SIF build, frozen parquet files and container smoke."
  while [[ ! -s preflight/container-smoke.json ]]; do
    if ! tmux has-session -t '=endless-skyrl-data-check' 2>/dev/null; then
      report "Data finalization is incomplete. See preflight/data-finalize.log."
      exit 1
    fi
    sleep 30
  done
fi

wait_for_gpus() {
  local devices
  report "Waiting for allocated physical GPU 0,1,2,3 to become idle."
  while true; do
    if devices=$(nvidia-smi -i "$ENDLESS_GPU_IDS" --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader,nounits) &&
       printf '%s\n' "$devices" | awk -F, 'NF != 4 || $2 !~ /H20-3e/ || $3 > 512 || $4 > 0 || seen[$1]++ {bad=1} END {exit (bad || NR != 4)}'; then
      report "Four allocated H20-3e GPUs are idle."
      return
    fi
    sleep 30
  done
}

if [[ ! -s runs/base-eval/validation.json ]]; then
  wait_for_gpus
  report "Starting base Pass@1 on 192 validation tasks."
  start=$SECONDS
  bash baseline/launch.sh eval base-eval
  printf '%s\n' "$((SECONDS - start))" > preflight/base-eval-seconds.txt
fi
if [[ ! -s preflight/pilot-resume.json ]]; then
  if [[ ! -s runs/checkpoint-pilot/checkpoints/global_step_10/trainer_state.pt ]]; then
    wait_for_gpus
    report "Starting 10-step PPO checkpoint pilot."
    bash baseline/launch.sh pilot checkpoint-pilot --pause-at 10
  fi
  if [[ ! -s runs/checkpoint-pilot/steps/000011.json ]]; then
    wait_for_gpus
    report "Restarting PPO pilot from the native latest checkpoint."
    bash baseline/launch.sh pilot checkpoint-pilot
  fi
  "$root/.venv/bin/python" baseline/check_resume.py runs/checkpoint-pilot
fi
"$root/.venv/bin/python" -c '
import json
import os
from pathlib import Path
import shutil
from prepare import write_json
pilot = json.loads(Path("preflight/pilot-resume.json").read_text())
evaluation = Path("preflight/base-eval-seconds.txt")
eval_seconds = int(evaluation.read_text()) if evaluation.is_file() else None
model_bytes = sum(item.stat().st_size for item in Path(os.environ["ENDLESS_MODEL_PATH"]).glob("*.safetensors"))
required = pilot["rolling_checkpoint_peak_bytes"] + 11 * model_bytes
available = shutil.disk_usage(Path.cwd()).free
projection = {**pilot, "projected_checkpoint_and_hf_bytes": required, "free_bytes": available,
              "validation_reference_seconds": eval_seconds}
if eval_seconds is not None:
    projection["projected_550_hours_including_11_validations"] = (
        pilot["projected_550_training_hours_excluding_eval"] + 11 * eval_seconds / 3600
    )
write_json(Path("preflight/training-projection.json"), projection)
print(json.dumps(projection, indent=2))
if available < required:
    raise SystemExit("Insufficient disk space for 550-step checkpoint and HF export plan")
'
wait_for_gpus
report "Starting or resuming the formal 550-step PPO run."
bash baseline/launch.sh train endless-ppo-550
report "Formal PPO process completed."
