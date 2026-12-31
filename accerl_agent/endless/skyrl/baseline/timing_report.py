"""Calculate elapsed and active PPO time from the existing SkyRL run logs."""

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re

SERVER_TZ = timezone(timedelta(hours=8))
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
EVENT = re.compile(
    r"\(entrypoint pid=(\d+)\).*?(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+)"
    r"\s+\|\s+INFO\s+\|\s+skyrl_train\.(trainer:train|utils\.tracking:log):\d+\s+-\s+(.*)"
)


def timestamp(value):
    return datetime.fromisoformat(value).replace(tzinfo=SERVER_TZ)


def command_timestamp(value):
    result = datetime.fromisoformat(value)
    if result.tzinfo is None:
        raise argparse.ArgumentTypeError("Use an ISO 8601 timestamp with a UTC offset")
    return result


def read_run_events(path):
    step_starts = {}
    completed = {}
    stopped = {}
    validation_starts = {}
    validation_spans = []
    with path.open(errors="replace", newline="\n") as log:
        for line in log:
            match = EVENT.search(ANSI.sub("", line))
            if not match:
                continue
            process, stamp, source, message = match.groups()
            time = timestamp(stamp)
            if source == "trainer:train":
                if message == "Started: 'step'":
                    step_starts[process] = time
                elif message == "Started: 'eval'":
                    validation_starts[process] = time
                elif message.startswith("Finished: 'eval'") and process in validation_starts:
                    validation_spans.append((validation_starts.pop(process), time))
                elif message.startswith("Stopped after rollout step "):
                    stopped[int(message.rsplit(" ", 1)[-1])] = time
            elif (step := re.fullmatch(r"Step (\d+):\s*", message)) and process in step_starts:
                completed[int(step[1])] = (step_starts[process], time)
    return completed, stopped, validation_spans, list(validation_starts.values())


def covered_seconds(windows, start, end):
    """Clip to the run window and merge overlapping intervals."""
    seconds = 0.0
    covered_until = start
    for left, right in sorted(windows):
        left = max(left, covered_until)
        right = min(right, end)
        if left < right:
            seconds += (right - left).total_seconds()
            covered_until = right
    return seconds


def report(run_dir, start, end, test_windows):
    completed, stopped, validation_spans, unpaired = read_run_events(run_dir / "console.log")
    if not completed:
        raise ValueError("No completed rollout steps were found in console.log")
    first_step, latest_step = min(completed), max(completed)
    start = start or completed[first_step][0]
    end = end or stopped.get(latest_step, completed[latest_step][1])
    if end <= start:
        raise ValueError("End must come after start")

    seen = {}
    for step, (_, finished_at) in sorted(completed.items()):
        path = run_dir / "steps" / f"{step:06d}.json"
        if start <= finished_at <= end and path.is_file():
            seen[step] = json.loads(path.read_text())

    validation_by_step = [
        {"rollout_step": step, "seconds": stats["timing/eval"]}
        for step, stats in seen.items() if "timing/eval" in stats
    ]
    duration = (end - start).total_seconds()
    validation = covered_seconds(validation_spans, start, end)
    test = covered_seconds(test_windows, start, end)
    excluded = covered_seconds(validation_spans + test_windows, start, end)
    return {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "completed_rollout_steps": len(seen),
        "last_completed_rollout_step": max(seen, default=None),
        "wall_seconds": duration,
        "validation_seconds": validation,
        "test_seconds_inside_run": test,
        "evaluation_overlap_seconds": max(0.0, validation + test - excluded),
        "wall_seconds_minus_validation_and_test": duration - excluded,
        "active_rollout_and_training_seconds": sum(stats["timing/step"] for stats in seen.values()),
        "validation_by_step": validation_by_step,
        "unpaired_validation_starts": [time.isoformat() for time in unpaired if start <= time <= end],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--start", type=command_timestamp)
    parser.add_argument("--end", type=command_timestamp)
    parser.add_argument("--test-window", type=command_timestamp, nargs=2, action="append",
                        metavar=("START", "END"), default=[])
    args = parser.parse_args()
    if any(end <= start for start, end in args.test_window):
        parser.error("Each test-window end must come after its start")
    print(json.dumps(report(args.run_dir, args.start, args.end, [tuple(x) for x in args.test_window]), indent=2))


if __name__ == "__main__":
    main()
