#!/usr/bin/env bash
set -euo pipefail
dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
session=${1:?tmux session required}
mode=${2:?Launch mode required}
run_dir=${3:?Run directory required}
shift 3
printf -v launch '%q ' bash "$dir/launch.sh" "$mode" "$run_dir" "$@"
tmux new-session -d -s "$session" "$launch"
tmux set-option -w -t "$session" remain-on-exit on
