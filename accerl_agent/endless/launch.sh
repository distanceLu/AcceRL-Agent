#!/usr/bin/env bash
set -euo pipefail
umask 077

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project="$(cd -- "$script_dir/../.." && pwd)"
cd "$project"
python_bin=/mnt/data/lcx4/miniforge3/envs/accerl-agent/bin/python
mode=${1:?Mode required: smoke, pressure, pilot, resume-check, train, resume, eval}
run_dir=${2:?Run directory required}
shift 2
mkdir -p "$run_dir"
run_dir="$(realpath -- "$run_dir")"
config=${ENDLESS_CONFIG:-$script_dir/full.json}

export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$project"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export RAY_ADDRESS=local
unset RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES
export XDG_CACHE_HOME="${ENDLESS_CACHE_ROOT:-$run_dir/cache}"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor"
export FLASHINFER_WORKSPACE_BASE="$XDG_CACHE_HOME/flashinfer"
mkdir -p "$FLASHINFER_WORKSPACE_BASE"

case "$mode" in
  smoke) exec "$python_bin" -m accerl_agent.endless.train smoke --config "$config" --run-dir "$run_dir" "$@" ;;
  pressure) flags=(--pressure) ;;
  pilot) flags=(--episodes 2560) ;;
  resume-check) flags=(--episodes 2560 --resume latest --verify-resume) ;;
  train) flags=(--episodes 140800) ;;
  resume) flags=(--resume latest) ;;
  eval)
    export CUDA_VISIBLE_DEVICES=${ENDLESS_GPU_IDS:-0,1,2,3}
    exec "$python_bin" -m accerl_agent.endless.evaluate --config "$config" --run-dir "$run_dir" "$@"
    ;;
  *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac

export CUDA_VISIBLE_DEVICES=${ENDLESS_GPU_IDS:-0,1,2,3}
idle=false
for attempt in 1 2 3 4 5 6 7 8 9 10; do
  probe="$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,name,memory.used --format=csv,noheader,nounits)"
  if printf '%s\n' "$probe" | awk -F, 'NF != 3 || $2 !~ /H20-3e/ || $3 > 1024 || seen[$1]++ {bad=1} END {exit (bad || NR != 4)}'; then
    idle=true
    break
  fi
  sleep 3
done
if [[ "$idle" != true ]]; then
  printf '%s\n' "$probe" >&2
  echo "Select four idle H20-3e devices with ENDLESS_GPU_IDS." >&2
  exit 1
fi

nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=timestamp,index,memory.used,utilization.gpu,utilization.memory,power.draw --format=csv,noheader -l 5 >>"$run_dir/gpu.csv" &
monitors=("$!")
vmstat -w -t 5 >>"$run_dir/host-cpu-memory.log" &
monitors+=("$!")
nvidia-smi dmon -i "$CUDA_VISIBLE_DEVICES" -s u -d 5 -o DT >>"$run_dir/gpu-sm.log" 2>&1 &
monitors+=("$!")
if command -v dcgmi >/dev/null; then
  dcgmi dmon -i "$CUDA_VISIBLE_DEVICES" -e 1002 -d 5000 >>"$run_dir/gpu-sm-active.log" 2>&1 &
  monitors+=("$!")
fi
trap 'kill "${monitors[@]}" 2>/dev/null || true' EXIT
"$python_bin" -m accerl_agent.endless.train train --config "$config" --run-dir "$run_dir" "${flags[@]}" "$@" 2>&1 | tee -a "$run_dir/console.log"
