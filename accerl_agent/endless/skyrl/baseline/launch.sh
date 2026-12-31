#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
default_model=/mnt/data/lcx4/SNR-GOPD/assets/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28
mode=${1:-}
run_name=${2:-}
[[ "$mode" =~ ^(eval|pilot|train)$ && "$run_name" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]] || {
  echo "Usage  ENDLESS_GPU_IDS=0,1,2,3 bash baseline/launch.sh {eval|pilot|train} RUN_NAME [arguments]" >&2
  exit 2
}
shift 2
umask 077
export PATH="$root/runtime/apptainer/bin:$root/.venv/bin:$PATH"
export PYTHONPATH="$root/baseline:$root/endless-terminals:$root/SkyRL/skyrl-train:$root/SkyRL/skyrl-train/skyrl-gym"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export HF_HOME="$root/runtime/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TORCHINDUCTOR_CACHE_DIR="$root/runtime/torchinductor"
export TRITON_CACHE_DIR="$root/runtime/triton"
export VLLM_CACHE_ROOT="$root/runtime/vllm"
export FLASHINFER_WORKSPACE_BASE="$root/runtime/flashinfer"
export LOGURU_LEVEL=${LOGURU_LEVEL:-INFO}
export APPTAINER_NO_MOUNT=home,cwd,hostfs,bind-paths
unset APPTAINER_BIND APPTAINER_BINDPATH SINGULARITY_BIND SINGULARITY_BINDPATH
export APPTAINER_CACHEDIR="$root/runtime/apptainer-cache"
export APPTAINER_TMPDIR="$root/runtime/apptainer-tmp"
export RAY_ADDRESS=local
export _SKYRL_USE_NEW_INFERENCE=0
export CUDA_VISIBLE_DEVICES=${ENDLESS_GPU_IDS:?Set ENDLESS_GPU_IDS to four allocated physical GPU indices}
export RAY_TMPDIR
if [[ -n "${ENDLESS_RAY_TMP_ROOT:-}" ]]; then
  RAY_TMPDIR=$(mktemp -d "$ENDLESS_RAY_TMP_ROOT/et.XXXXXXXX")
else
  RAY_TMPDIR=$(mktemp -d /tmp/endless-ray.XXXXXXXX)
fi
run_dir="$root/runs/$run_name"
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR" "$HF_HOME" "$run_dir"
exec 9>"$run_dir/launch.lock"
flock -n 9
[[ -x "$root/.venv/bin/python" && -s "$root/data/split.json" && -s "$root/preflight/container-smoke.json" ]]
git -C "$root/SkyRL" apply --reverse --check "$root/baseline/patches/skyrl-sync.patch"
probe=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader,nounits)
printf '%s\n' "$probe" | awk -F, 'NF != 4 || $2 !~ /H20-3e/ || $3 > 512 || $4 > 0 || seen[$1]++ {bad=1} END {exit (bad || NR != 4)}' || {
  printf '%s\n' "$probe" >&2
  echo "Four idle, allocated H20-3e GPUs are required." >&2
  exit 1
}
cd "$run_dir"
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=timestamp,index,memory.used,utilization.gpu,power.draw --format=csv,noheader -l 5 >>gpu.csv &
gpu_monitor=$!
monitors=("$gpu_monitor")
if command -v vmstat >/dev/null; then
  vmstat -w -t 5 >>host-cpu-memory.log &
  monitors+=("$!")
fi
trap 'kill "${monitors[@]}" 2>/dev/null || true' EXIT
"${root}/.venv/bin/python" -u "$root/baseline/run.py" "$mode" --run-dir "$run_dir" \
  --model "${ENDLESS_MODEL_PATH:-$default_model}" "$@" 2>&1 | tee -a console.log
