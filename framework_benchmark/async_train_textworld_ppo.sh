#!/usr/bin/env bash
# Slime asynchronous PPO on the frozen TextWorld games.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"
PYTHON_BIN=/mnt/data/lcx4/miniforge3/envs/accerl-agent/bin/python
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0,1,2,3
export PYTHONUNBUFFERED=1
export RAY_ADDRESS=local
export CUDA_DEVICE_MAX_CONNECTIONS=1
export TW_CPU_WORKERS="${TW_CPU_WORKERS:-24}"
export TW_RATIO_DIAGNOSTICS="${TW_RATIO_DIAGNOSTICS:-1}"

SEED="${SEED:-42}"
RUN_NAME="$(date +%Y-%m-%d_%H-%M-%S)_async_ppo_ep3_seed${SEED}_$$"
LOG_DIR="${LOG_DIR:-$PROJECT_ROOT/runs/TextWorld_Slime/$RUN_NAME}"
HF_CHECKPOINT="${HF_CHECKPOINT:-/mnt/data/lcx4/hf_cache/Qwen1.5-MoE-A2.7B-Chat}"
MEGATRON_CHECKPOINT="${MEGATRON_CHECKPOINT:-$SCRIPT_DIR/artifacts/conversion_v1/checkpoint}"
PROMPT_DATA="${PROMPT_DATA:-$SCRIPT_DIR/prepared_v2/train.jsonl}"
export TW_EVENT_DIR="$LOG_DIR/events"
export TENSORBOARD_DIR="${TENSORBOARD_DIR:-$LOG_DIR/tensorboard}"

[[ -x "$PYTHON_BIN" ]] || { echo "Missing Python: $PYTHON_BIN" >&2; exit 1; }
[[ -r "$HF_CHECKPOINT/config.json" ]] || { echo "Missing HF config: $HF_CHECKPOINT/config.json" >&2; exit 1; }
[[ -r "$MEGATRON_CHECKPOINT/latest_checkpointed_iteration.txt" ]] || {
  echo "Missing converted Megatron checkpoint: $MEGATRON_CHECKPOINT" >&2
  exit 1
}
[[ -r "$PROMPT_DATA" ]] || { echo "Missing frozen TextWorld prompt manifest: $PROMPT_DATA" >&2; exit 1; }
source "$SCRIPT_DIR/model_qwen15_moe.sh"

# Independent Actor and Critic alternate on GPUs 0–2. SGLang rolls out on GPU 3.
# The TextWorld hook computes action-token GAE from the Critic's values in eager PyTorch.
cmd=("$PYTHON_BIN" -m framework_benchmark.launch_slime --async-train
  "${MODEL_ARGS[@]}"
  --hf-checkpoint "$HF_CHECKPOINT"
  --ref-load "$MEGATRON_CHECKPOINT"
  --prompt-data "$PROMPT_DATA"
  --input-key prompt --metadata-key metadata
  --actor-num-nodes 1 --actor-num-gpus-per-node 3
  --rollout-num-gpus 1 --rollout-num-gpus-per-engine 1
  --offload-train --no-offload-rollout
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1
  --context-parallel-size 1 --expert-model-parallel-size 3
  --custom-megatron-init-path framework_benchmark.qwen2_router.install
  --custom-generate-function-path framework_benchmark.slime_adapter.generate
  --custom-rollout-log-function-path framework_benchmark.textworld_logging.log_rollout
  --custom-advantage-function-path framework_benchmark.slime_adapter.compute_advantages
  --advantage-estimator ppo
  --gamma 0.9975 --lambd 0.9873
  --eps-clip 0.1 --eps-clip-high 0.1
  --early-stop-kl "${EARLY_STOP_KL:-0.01}"
  --normalize-advantages --kl-coef 0
  --use-rollout-logprobs --update-weights-interval 1
  --num-critic-only-steps 0
  --num-rollout 2500 --rollout-batch-size 192 --global-batch-size 192
  --num-steps-per-rollout 1 --n-samples-per-prompt 1
  --rollout-temperature 1 --rollout-top-p 1 --rollout-top-k -1
  --rollout-max-response-len 16 --rollout-max-context-len 4096
  --rollout-data-transport object-store
  --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0
  --use-distributed-optimizer
  --use-dynamic-batch-size --max-tokens-per-gpu 8192
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 1
  --sglang-mem-fraction-static 0.6 --sglang-max-running-requests 128
  --sglang-disable-cuda-graph --sglang-enable-metrics
  --attention-backend flash --bf16 --seed "$SEED"
  --use-tensorboard
  --save "$LOG_DIR/checkpoints" --save-interval 100 --save-total-limit 1
  --save-full-ppo-checkpoint
)
if [[ -n "${RESUME_FROM:-}" ]]; then
  cmd+=(--load "$RESUME_FROM")
fi
cmd+=("$@")

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "${cmd[@]}"
  printf '\n'
  exit 0
fi

mkdir -p "$LOG_DIR"
printf 'Project: %s\nGPUs: %s\nLogs: %s\nTensorBoard: %s\n' "$PROJECT_ROOT" "$CUDA_VISIBLE_DEVICES" "$LOG_DIR" "$TENSORBOARD_DIR"
{
  printf '%q ' "${cmd[@]}"
  printf '\n'
} > "$LOG_DIR/launch_command.sh"
"${cmd[@]}" 2>&1 | tee "$LOG_DIR/console.log"
