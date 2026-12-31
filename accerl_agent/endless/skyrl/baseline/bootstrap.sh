#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
umask 077
mkdir -p "$root"/{runtime,preflight}
case "${1:-}" in
  python)
    uv_bin=${ENDLESS_UV_BIN:-/mnt/data/lcx4/miniforge3/envs/why_vllm2/bin/uv}
    export UV_PYTHON_INSTALL_DIR="$root/runtime/python"
    export UV_CACHE_DIR="$root/runtime/uv-cache"
    export UV_PROJECT_ENVIRONMENT="$root/.venv"
    export TMPDIR="$root/runtime/tmp"
    mkdir -p "$TMPDIR"
    "$uv_bin" python install 3.12.12
    "$uv_bin" sync --project "$root/SkyRL/skyrl-train" --locked --python 3.12.12 --extra vllm
    if ! "$root/.venv/bin/python" -c 'import torch, flash_attn_2_cuda'; then
      wheel="$root/runtime/flash_attn-2.8.3+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
      if [[ ! -f "$wheel" ]]; then
        curl -fL --retry 3 https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl -o "$wheel"
      fi
      sha256sum "$wheel" > "$root/preflight/flash-attn-wheel.sha256"
      "$uv_bin" pip install --python "$root/.venv/bin/python" --no-deps "$wheel"
    fi
    "$root/.venv/bin/python" -c 'import torch, flash_attn, flash_attn_2_cuda; print(torch.__version__, flash_attn.__version__, flash_attn_2_cuda.__file__)' > "$root/preflight/flash-attn-runtime.txt"
    "$uv_bin" pip freeze --python "$root/.venv/bin/python" > "$root/preflight/python-freeze.txt"
    "$root/.venv/bin/python" -c 'import platform, torch, ray, vllm; print(platform.python_version(), torch.__version__, torch.version.cuda, torch.cuda.nccl.version(), ray.__version__, vllm.__version__)' | tee "$root/preflight/runtime-versions.txt"
    ;;
  apptainer)
    apptainer_installer="$root/runtime/install-apptainer-1.4.5.sh"
    apptainer_rpm="$root/runtime/apptainer-1.4.5-1.x86_64.rpm"
    curl -fL --retry 3 https://raw.githubusercontent.com/apptainer/apptainer/v1.4.5/tools/install-unprivileged.sh -o "$apptainer_installer"
    curl -fL --retry 3 https://github.com/apptainer/apptainer/releases/download/v1.4.5/apptainer-1.4.5-1.x86_64.rpm -o "$apptainer_rpm"
    bash "$apptainer_installer" -e -d el8 -v "$apptainer_rpm" "$root/runtime/apptainer" | tee "$root/preflight/apptainer-install.log"
    sha256sum "$apptainer_installer" "$apptainer_rpm" > "$root/preflight/apptainer-downloads.sha256"
    "$root/runtime/apptainer/bin/apptainer" --version | tee "$root/preflight/apptainer-version.txt"
    ;;
  *)
    echo "Usage  bash baseline/bootstrap.sh {python|apptainer}" >&2
    exit 2
    ;;
esac
