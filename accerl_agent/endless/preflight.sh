#!/usr/bin/env bash
set -euo pipefail
umask 077
dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
output=${1:?Preflight output directory required}
mkdir -p "$output"
output="$(realpath -- "$output")"
python_bin=/mnt/data/lcx4/miniforge3/envs/accerl-agent/bin/python

record() {
  printf '%s %s\n' "$(date -Iseconds)" "$1" | tee -a "$output/status.log"
}

pressure_passed() {
  local metrics="$output/pressure/boundaries/0001.json"
  [[ -s "$metrics" ]] && "$python_bin" -c '
import json
import sys
with open(sys.argv[1]) as file:
    result = json.load(file)
sys.exit(not (
    result["completed"] == 256 and result["optimizer_step"] >= 1
    and result["accepted"] >= 192 and result["failed"] <= 12
    and result["policy_version"] >= 1
))
' "$metrics"
}

main() {
  trap 'record "failed at line $LINENO"' ERR
  record "offline environment smoke"
  bash "$dir/launch.sh" smoke "$output/smoke"
  record "four-GPU pressure test"
  if pressure_passed; then
    record "verified existing 256-episode pressure result"
  else
    bash "$dir/launch.sh" pressure "$output/pressure"
    pressure_passed
  fi
  export ENDLESS_CACHE_ROOT="$output/pressure/cache"
  record "2560-episode pilot"
  bash "$dir/launch.sh" pilot "$output/pilot" --resume latest
  record "pilot exited, restoring in a new process"
  bash "$dir/launch.sh" resume-check "$output/pilot"
  record "preflight passed"
}

main "$@"
