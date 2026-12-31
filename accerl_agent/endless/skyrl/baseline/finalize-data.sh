#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
umask 077
exec > >(tee -a "$root/preflight/data-finalize.log") 2>&1
flock "$root/preflight/sif-build.lock" test -s "$root/build/batch.json"
bash "$root/baseline/build-sifs.sh" --workers "${ENDLESS_BUILD_WORKERS:-20}" --retry-failed
export PATH="$root/runtime/apptainer/bin:$root/.venv/bin:$PATH"
export APPTAINER_CACHEDIR="$root/runtime/apptainer-cache"
export APPTAINER_TMPDIR="$root/runtime/apptainer-tmp"
export APPTAINER_NO_MOUNT=home,cwd,hostfs,bind-paths
unset APPTAINER_BIND APPTAINER_BINDPATH SINGULARITY_BIND SINGULARITY_BINDPATH
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$root/baseline:$root/endless-terminals:$root/SkyRL/skyrl-train/skyrl-gym"
"$root/.venv/bin/python" -c '
from collections import Counter
import json
from pathlib import Path
from prepare import write_json

root = Path.cwd()
results = json.loads((root / "data/build_results.json").read_text())
split = json.loads((root / "data/split.json").read_text())
counts = Counter((item["status"], item.get("phase", item.get("exclusion", "missing_files"))) for item in results)
summary = {
    "original_tasks": len(results),
    "train": len(split["train"]),
    "validation": len(split["validation"]),
    "sif_bytes": sum(item.get("image_bytes", 0) for item in results),
    "outcomes": {"/".join(key): count for key, count in sorted(counts.items())},
}
write_json(root / "preflight/data-summary.json", summary)
print(json.dumps(summary, indent=2))
'
"$root/.venv/bin/python" "$root/baseline/container_smoke.py"
