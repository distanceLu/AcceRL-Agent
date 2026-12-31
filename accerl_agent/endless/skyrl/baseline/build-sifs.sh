#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
umask 077
export PATH="$root/runtime/apptainer/bin:$root/.venv/bin:$PATH"
export APPTAINER_CACHEDIR="$root/runtime/apptainer-cache"
export APPTAINER_TMPDIR="$root/runtime/apptainer-tmp"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="$root/runtime/huggingface"
unset APPTAINER_BIND APPTAINER_BINDPATH SINGULARITY_BIND SINGULARITY_BINDPATH
model=${ENDLESS_MODEL_PATH:-/mnt/data/lcx4/SNR-GOPD/assets/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28}
mkdir -p "$root/preflight"
exec 9>"$root/preflight/sif-build.lock"
flock -n 9
nice -n 8 "${root}/.venv/bin/python" "${root}/baseline/prepare.py" --root "$root" \
  --ubuntu "$root/runtime/images/ubuntu_22.04.sif" --model "$model" "$@" \
  2>&1 | tee -a "$root/preflight/sif-build.log"
