"""Plot SkyRL and AcceRL-Full Pass@1 from completed evaluation points."""

import argparse
import csv
import json
import math
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def skyrl_points(run):
    initial = run.parent / "base-eval" / "validation.json"
    if not initial.is_file():
        raise FileNotFoundError(initial)
    accuracy = "eval/all/pass_at_1"
    rows = [dict(step=0, pass_at_1=read(initial)[accuracy], episodes=0, generated_tokens=0,
                 training_tokens=0, wall_seconds=0.0)]
    for path in (run / "exports").glob("global_step_*/validation.json"):
        step = int(path.parent.name.rsplit("_", 1)[-1])
        stats = read(run / "steps" / f"{step:06d}.json")
        rows.append(dict(
            step=step, pass_at_1=read(path)[accuracy],
            episodes=int(stats["benchmark/cumulative_episodes"]),
            generated_tokens=int(stats["benchmark/cumulative_generated_tokens"]),
            training_tokens=int(stats["benchmark/cumulative_train_tokens"]),
            wall_seconds=stats["benchmark/cumulative_active_seconds"],
        ))
    return sorted(rows, key=lambda row: row["step"])


def full_points(run, initial):
    # Both runs start at the exact same model and use the shared SkyRL
    # evaluator. The measured initial SkyRL evaluation anchors both curves.
    points = [dict(initial)]
    for path in (run / "exports").glob("episodes-*/validation.json"):
        data = read(path)
        if data["validation_size"] != 192:
            raise ValueError(f"Unexpected validation cardinality in {path}")
        points.append(dict(
            step=data["equivalent_step"], pass_at_1=data["metrics"]["eval/all/pass_at_1"],
            episodes=data["completed"], generated_tokens=data["generated_tokens"],
            training_tokens=data["training_tokens"], wall_seconds=data["wall_seconds"],
        ))
    if len(points) <= 1:
        raise ValueError("AcceRL-Full has no completed periodic validation")
    return sorted(points, key=lambda row: row["step"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skyrl-run", type=Path, required=True)
    parser.add_argument("--full-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    skyrl = skyrl_points(args.skyrl_run)
    series = {"SkyRL": skyrl, "AcceRL-Full": full_points(args.full_run, skyrl[0])}
    args.output.mkdir(parents=True, exist_ok=True)
    columns = ["run", "step", "pass_at_1", "wall_seconds", "episodes", "generated_tokens", "training_tokens"]
    with (args.output / "pass_at_1.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for name, rows in series.items():
            writer.writerows(dict(run=name, **row) for row in rows)

    from PIL import Image, ImageDraw, ImageFont

    figure = Image.new("RGB", (2000, 1400), "white")
    draw = ImageDraw.Draw(figure)
    font = ImageFont.load_default(size=26)
    ink = "#182436"
    colors = ("#4065a6", "#bf4a3c")
    metrics = (
        ("wall_seconds", "Run wall-clock time (hours)", 3600),
        ("episodes", "Training rollout episodes", 1),
        ("generated_tokens", "Rollout tokens (millions)", 1e6),
        ("training_tokens", "Training token uses (millions)", 1e6),
    )
    maximum = max(row["pass_at_1"] for rows in series.values() for row in rows)
    ymax = max(.2, math.ceil(maximum * 5) / 5)
    draw.text((82, 35), "Endless Terminals validation Pass@1", ink, font=font)
    for index, (name, color) in enumerate(zip(series, colors)):
        x = 1320 + index * 300
        draw.line((x, 54, x + 40, 54), fill=color, width=6)
        draw.text((x + 51, 54), name, ink, font=font, anchor="lm")
    for panel, (key, label, units) in enumerate(metrics):
        left, top = 128 + panel % 2 * 1000, 115 + panel // 2 * 620
        right, bottom = left + 816, top + 495
        maximum = max(row[key] for rows in series.values() for row in rows) / units
        tick = maximum / 4
        magnitude = 10 ** math.floor(math.log10(max(tick, 1e-12)))
        xmax = max(1, math.ceil(tick / magnitude) * magnitude * 4)
        for index in range(5):
            x = left + index * (right - left) / 4
            y = bottom - index * (bottom - top) / 4
            draw.line((x, top, x, bottom), fill="#e2e7ef", width=2)
            draw.line((left, y, right, y), fill="#e2e7ef", width=2)
            draw.text((x, bottom + 16), f"{index * xmax / 4:,.3g}", ink, font=font, anchor="mt")
            draw.text((left - 14, y), f"{index * ymax / 4:.0%}", ink, font=font, anchor="rm")
        draw.line((left, top, left, bottom, right, bottom), fill=ink, width=3)
        draw.text(((left + right) / 2, bottom + 54), label, ink, font=font, anchor="mt")
        for rows, color in zip(series.values(), colors):
            points = [
                (left + row[key] / (units * xmax) * (right - left),
                 bottom - row["pass_at_1"] / ymax * (bottom - top))
                for row in rows
            ]
            draw.line(points, fill=color, width=5)
            for x, y in points:
                draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=color)
    figure.save(args.output / "pass_at_1.png", dpi=(180, 180))
    figure.save(args.output / "pass_at_1.pdf", resolution=180.0)


if __name__ == "__main__":
    main()
