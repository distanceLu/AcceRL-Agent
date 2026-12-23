"""Run the original SkyRL standalone evaluator on an Endless HF actor."""

import argparse
import json
import os
from pathlib import Path
import time

from accerl_agent.endless.environment import skyrl_environment
from accerl_agent.endless.state import write_json


def main():
    import subprocess

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    conf = json.loads(args.config.read_text())
    root = Path(conf["skyrl_root"])
    run = args.run_dir.resolve()
    env = skyrl_environment(root, run)
    env["_SKYRL_USE_NEW_INFERENCE"] = "0"
    model = args.model or Path(conf["model"])
    started = time.monotonic()
    subprocess.run(
        [str(root / ".venv/bin/python"), str(root / "baseline/run.py"), "eval", "--run-dir", str(run),
         "--model", str(model.resolve())],
        cwd=root, env=env, check=True,
    )
    elapsed = time.monotonic() - started
    result = json.loads((run / "validation.json").read_text())
    write_json(run / "evaluation-summary.json", dict(metrics=result, seconds=elapsed, model=os.fspath(model)))


if __name__ == "__main__":
    main()
