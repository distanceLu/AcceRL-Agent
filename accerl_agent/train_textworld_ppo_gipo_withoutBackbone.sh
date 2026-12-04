#!/usr/bin/env bash
# Separate actor and critic backbones with the 2026-11-19 10:55 shared-run settings.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export ACCERL_RUN_VARIANT=withoutBackbone
export EARLY_STOP_KL=0.01
export TOKEN_FILTER_KL_THRESHOLD=0.02

# Pass --stop-after-steps 2 for a short run with the same batch and LR schedule.
exec bash "$script_dir/train_textworld_ppo_gipo_varlenPack.sh" \
  --token-level-filter --separate-critic-backbone --gradient-checkpointing "$@"


# 11-20 16:03 actor-critic分离