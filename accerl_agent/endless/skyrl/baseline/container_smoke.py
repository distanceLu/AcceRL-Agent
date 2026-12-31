"""Verify persistence, clean reset, hidden files, timeout and binary scoring."""
import json
from pathlib import Path
import random

from prepare import VERIFIER_PATH, write_json
from terminal_env import EndlessEnvironment

ROOT = Path(__file__).resolve().parents[1]
KNOWN_TASK = "task_000000_0063591c"
DONE = "<action>done</action>"


def open_env(task, max_time=300):
    extras = {"extra_info": {"task_dir": str(ROOT / "tasks" / task), "max_time": max_time}, "task_id": task}
    return EndlessEnvironment(extras=extras)


def command(env, shell):
    output = env.step(f"<command>{shell}</command>")
    if output["done"] or "(exit_code=0)" not in output["observations"][0]["content"]:
        raise RuntimeError("Smoke command failed")
    return output


def main():
    split = json.loads((ROOT / "data/split.json").read_text())
    results = {}
    samples = random.Random(42).sample(sorted(split["train"] + split["validation"]), 3)
    for task in samples:
        env = open_env(task)
        try:
            command(env, f"test ! -e {VERIFIER_PATH} && test ! -e /home/user/test_final.py")
            command(env, "test \"$(awk 'NR>2 {n++} END {print n}' /proc/net/dev)\" -eq 1")
            command(env, "test ! -e /tmp/endless_smoke_probe && printf test > /tmp/endless_smoke_probe")
            command(env, 'test "$(cat /tmp/endless_smoke_probe)" = test')
        finally:
            env.close()
        env = open_env(task)
        try:
            command(env, "test ! -e /tmp/endless_smoke_probe")
        finally:
            env.close()
        results[task] = "multiple turns, private verifier, clean reset"

    if KNOWN_TASK not in split["train"] + split["validation"]:
        raise RuntimeError("Encoding-migration fixture did not qualify")
    env = open_env(KNOWN_TASK)
    try:
        assert env.step(DONE)["reward"] == 0.0
    finally:
        env.close()
    env = open_env(KNOWN_TASK)
    try:
        command(env, "iconv -f ISO-8859-1 -t UTF-8 /home/user/configs/legacy.conf > /home/user/configs/legacy.conf.utf8")
        command(env, """printf '%s | %s | %s | ISO-8859-1 | UTF-8 | OK\n' "$(date -u '+%Y-%m-%d %H:%M:%S')" /home/user/configs/legacy.conf /home/user/configs/legacy.conf.utf8 > /home/user/change_logs/encoding_migration.log""")
        assert env.step(DONE)["reward"] == 1.0
    finally:
        env.close()
    env = open_env(KNOWN_TASK, max_time=0)
    try:
        output = env.step(DONE)
        assert output["done"] and output["reward"] == 0.0 and output["metadata"]["timed_out"]
    finally:
        env.close()
    write_json(ROOT / "preflight/container-smoke.json", {"tasks": results, "reward_0_1": True, "timeout": True})


if __name__ == "__main__":
    main()
