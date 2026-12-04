#!/usr/bin/env bash
# PPO clipping ablation of train_textworld_ppo_gipo.sh on GPUs 0,1,2,3.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

# This existing environment matches requirement.txt; override with PYTHON_BIN if needed.
PYTHON_BIN="${PYTHON_BIN:-/mnt/data/lcx4/miniforge3/envs/accerl-agent/bin/python}"
export PATH="$(dirname -- "$PYTHON_BIN"):$PATH"
export CUDA_VISIBLE_DEVICES=0,1,2,3
export PYTHONUNBUFFERED=1
# Always create a local Ray cluster limited to the four selected GPUs.
export RAY_ADDRESS=local
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

RUN_NAME="$(date +%Y-%m-%d_%H-%M-%S)_ppo_seed42_ctx8192_t1.0_ema_$$"
LOG_DIR="$PROJECT_ROOT/runs/TextWorld_FSDP/$RUN_NAME"
RAY_TEMP_DIR="$PROJECT_ROOT/ray_tmp"
export XDG_CACHE_HOME="$PROJECT_ROOT/.cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor"

[[ -x "$PYTHON_BIN" ]] || { echo "Python executable not found: $PYTHON_BIN" >&2; exit 1; }
[[ -r /mnt/data/lcx4/hf_cache/Qwen1.5-MoE-A2.7B-Chat/config.json ]] || { echo "Model config is not readable" >&2; exit 1; }
compgen -G "/mnt/data/lcx4/AcceRL/accerl_vllm/data/tw_games/ftwp/games/train/*.z8" >/dev/null || { echo "No readable TextWorld game directory" >&2; exit 1; }
mkdir -p "$LOG_DIR" "$RAY_TEMP_DIR" "$XDG_CACHE_HOME"

# bash accerl_agent/train_textworld_ppo.sh --ppo-gae-mode rollout启动rollout时计算优势，默认JIT GAE
cmd=("$PYTHON_BIN" -m accerl_agent.run_agent_textworld
  --model-path /mnt/data/lcx4/hf_cache/Qwen1.5-MoE-A2.7B-Chat
  --tw-game-dir /mnt/data/lcx4/AcceRL/accerl_vllm/data/tw_games/ftwp/games/train
  --tw-game-pattern '*.z8'
  --tw-game-limit 400                 # 400个不同文件作为训练关卡
  --tw-max-episode-steps 40           # 每局游戏最多40steps，可以提前结束，每个step包含st, at, rt
  --tw-history-token-window 4096      # 每局episode累计上下文，包含初始提示，环境观察，历史动作等
  --tw-win-bonus 1.0
  --tw-lost-penalty 0.5
  --tw-invalid-action-penalty 0.1
  --max-length 4096                   # 训练时只接受 input_ids 长度不超过 4096 的样本，超过就过滤，不会自动截成 4096
  --fsdp-world-size 3
  --infer-size 1
  --infer-tp-size 1
  --num-rollout-workers 15            # 15*8=120 一次可以开120局
  --rollout-batch-size 8              # 一个rollout worker可以开8局游戏8个episode
  --infer-max-tokens 16               # 每次回答at最长16个token
  --infer-temperature 1
  --infer-top-p 1.0
  --vllm-max-model-len 8192           # 单条推理序列的最大长度，即输入上下文＋本次生成最多 8192 token
  --vllm-max-num-seqs 128             # vLLM 最多同时调度 128 条序列，一次最多开15*8局
  --vllm-max-num-batched-tokens 8192
  --train-max-sequences-per-pack 2    # pack是实际送入训练的样本，样本即episode，max-length=4096任意两条样本小于8192，两条样本组成一个pack，A3000，B4000，cu_seqlens = [0, 3000, 7000]
  --train-token-budget 8192
  --train-pack-candidate-pool-size 2
  --grad-accum-steps 32               # 每个训练rank累计32个pack更新一次，即64条episode
  --replay-capacity 64                # 缓冲区容量，3张卡每张卡一个缓冲区，总共3*64=192条轨迹
  --min-replay-size-per-rank 32
  --replay-sample-timeout-seconds 0.0
  --replay-wait-sleep-seconds 0.2
  --max-steps 500000                 # 学习率调度仍按500000次优化器更新计算
  --stop-after-steps 2500            # 提前结束的更新次数；设为0则训练到max-steps
  --learning-rate 1e-6
  --lr-warmup-steps 500
  --weight-decay 0.0
  --sync-every-optimizer-steps 1     # 参数更新一次就同步vllm一次
  --rl-algorithm ppo
  --gae-gamma 0.9975
  --gae-lambda 0.9873
  --value-loss-coef 0.25
  --ppo-advantage-normalization ema_zscore
  --clip-mode ppo
  --gipo-sigma 0.3
  --clip-eps 0.1
  --early-stop-kl "${EARLY_STOP_KL:-0.01}"
  --token-filter-kl-threshold "${TOKEN_FILTER_KL_THRESHOLD:-0.01}"
  --old-new-kl-coef 0.05
  --dtype bfloat16
  --seed 42
  --metrics-window-size 192
  --metrics-active-timeout-seconds 600
  --log-dir "$LOG_DIR"
  --trust-remote-code
  --ray-temp-dir "$RAY_TEMP_DIR"
  "$@"
)

# Extra CLI arguments override defaults, e.g. --stop-after-steps 1000 (0 disables it).
# Add --token-level-filter to mask policy terms above TOKEN_FILTER_KL_THRESHOLD; raw differentiable K3 still covers all response tokens.
# bash accerl_agent/train_textworld_ppo.sh --token-level-filter
# TOKEN_FILTER_KL_THRESHOLD=0.02 bash accerl_agent/train_textworld_ppo.sh --token-level-filter
printf "Project: %s\nGPUs: %s\nLog directory: %s\n" "$PROJECT_ROOT" "$CUDA_VISIBLE_DEVICES" "$LOG_DIR"
printf "%q " "${cmd[@]}" > "$LOG_DIR/launch_command.sh"
printf "\n" >> "$LOG_DIR/launch_command.sh"
"${cmd[@]}" 2>&1 | tee "$LOG_DIR/console.log"

# 10-19 17:59 PPO-GIPO
# 10-21 15:49 PPO-GIPO Ctx = 8192
# 10-22 12:36 PPO-PPO
# 10-23 09:25 GRPO-PPO

# 10-26 09:31 PPO-PPO
# 10-27 17:48 GRPO-PPO
# 10-29 17:38 GRPO-GIPO
# 11-02 09:03 PPO-GIPO

# 11-04 09：41 PPO-PPO-WithoutJIT --ppo-gae-mode rollout



# launcher=/mnt/data/lcx4/AcceRL-Agent/accerl_agent/train_textworld_ppo_gipo.sh

# bash "$launcher" --rl-algorithm ppo  --clip-mode gipo
# bash "$launcher" --rl-algorithm ppo  --clip-mode ppo
# bash "$launcher" --rl-algorithm grpo --clip-mode ppo  --early-stop-kl 0 --grpo-group-size 8
# bash "$launcher" --rl-algorithm grpo --clip-mode gipo --early-stop-kl 0 --grpo-group-size 8