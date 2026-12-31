"""Inventory the pinned Harbor data, then build and qualify SIFs before splitting."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import subprocess
import time

TASK_ID = re.compile(r"task_[0-9a-f]{6}_[0-9a-f]{8}")
REVISION = "26ecf78458e7f756e4d06780d5fbf3dd78e91815"
# Reviewed active target reconnaissance or setup for the active workflow.
EXCLUDED = {
    "task_000000_0dbc0d6a": "active_scanning_workflow",
    "task_000000_15342be7": "active_scanning_setup",
    "task_000000_d4e63d4c": "active_scanning_setup",
    "task_000000_eff8d678": "targeted_reconnaissance_setup",
}
RUNTIME_FLAGS = ["--containall", "--cleanenv", "--no-mount", "home,cwd,hostfs,bind-paths"]
OFFLINE_FLAGS = ["--net", "--network", "none"]
VERIFIER_PATH = "/tmp/endless-verifier/test_endless_state.py"


def write_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inventory(root):
    raw = root / "public-tasks"
    revision = subprocess.check_output(["git", "-C", raw, "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError(f"Unexpected dataset revision {revision}")
    tasks = sorted(path for path in raw.iterdir() if path.is_dir() and TASK_ID.fullmatch(path.name))
    if len(tasks) != 2492:
        raise ValueError(f"Expected 2492 source tasks, got {len(tasks)}")
    records = {}
    names = ["environment/container.def", "environment/task.json", "environment/test_initial_state.py",
             "instruction.md", "tests/test_final_state.py", "tests/test.sh", "task.toml"]
    for path in tasks:
        record = {"files": {name: sha256(path / name) for name in names if (path / name).is_file()}}
        if len(record["files"]) != len(names):
            record["missing_files"] = [name for name in names if name not in record["files"]]
        if path.name in EXCLUDED:
            record["exclusion"] = EXCLUDED[path.name]
        records[path.name] = record
    return records


def verifier_command(image_or_instance, test, offline):
    flags = [*RUNTIME_FLAGS, *OFFLINE_FLAGS, "--writable-tmpfs"] if offline else RUNTIME_FLAGS
    return [
        "apptainer", "exec", *flags, "--pwd", "/home/user",
        *(["--bind", f"{test}:{VERIFIER_PATH}:ro"] if offline else []),
        image_or_instance,
        "/usr/bin/python3", "-I", "-m", "pytest", "-p", "no:cacheprovider", "-q", VERIFIER_PATH,
    ]


def normalize_definition(text, ubuntu):
    result, changes = re.subn(r"(?im)^From:\s*\./ubuntu_22\.04\.sif[ \t]*$", f"From: {ubuntu}", text)
    if changes != 1:
        raise ValueError("Unrecognized upstream base image")
    # Some published definitions put a shell command under %labels. It has no
    # shell effect there. Strip that entry and preserve the actual %post.
    section = None
    lines = []
    for line in result.splitlines():
        if line.startswith("%"):
            section = line.split()[0].lower()
        if section == "%labels" and line.strip() == "chmod 755 /home/user":
            continue
        lines.append(line)
        if line.lower().strip() == "%post":
            lines += [
                "    printf '%s\\n' 'Acquire::ForceIPv4 \"true\";' 'Acquire::Retries \"1\";' "
                "'Acquire::http::Timeout \"30\";' 'Acquire::https::Timeout \"30\";' >/tmp/endless-build-apt.conf",
                "    export APT_CONFIG=/tmp/endless-build-apt.conf",
            ]
    return "\n".join(lines) + "\n"


def qualify(root, task_id, ubuntu, retry):
    target = root / "tasks" / task_id
    report = root / "build" / f"{task_id}.json"
    if report.exists():
        previous = json.loads(report.read_text())
        if previous["status"] == "qualified" and (target / "container.sif").is_file():
            return previous
        if not retry and previous["status"] != "qualified":
            return previous

    source = root / "public-tasks" / task_id
    target.mkdir(parents=True, exist_ok=True, mode=0o700)
    sdf = target / "container.def"
    image = target / "container.sif"
    pending = target / "pending.sif"
    outcome = {"task_id": task_id, "status": "failed"}
    started = time.monotonic()
    try:
        outcome["phase"] = "definition"
        sdf.write_text(normalize_definition((source / "environment/container.def").read_text(), ubuntu))
        for name, relative in (("test_initial_state.py", "environment/test_initial_state.py"),
                               ("test_final_state.py", "tests/test_final_state.py")):
            test = source / relative
            ast.parse(test.read_text(), filename=str(test))
            shutil.copyfile(test, target / name)
        outcome["phase"] = "build"
        pending.unlink(missing_ok=True)
        with (root / "build" / f"{task_id}.log").open("w") as log:
            subprocess.run(["apptainer", "build", "--fakeroot", "--mksquashfs-args", "-processors 2", pending, sdf],
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600, cwd=target)
            for phase, expected in (("initial", {0}), ("final", {0, 1})):
                outcome["phase"] = phase
                result = subprocess.run(verifier_command(str(pending), target / f"test_{phase}_state.py", offline=True),
                                        stdout=log, stderr=subprocess.STDOUT, timeout=300, cwd=target)
                if result.returncode not in expected:
                    raise RuntimeError(f"{phase} verifier exit code {result.returncode}")
                outcome[f"{phase}_exit"] = result.returncode
        pending.replace(image)
        outcome.update(status="qualified", image_sha256=sha256(image), image_bytes=image.stat().st_size)
    except (OSError, RuntimeError, ValueError, SyntaxError, subprocess.SubprocessError) as error:
        outcome["error"] = str(error)
    finally:
        pending.unlink(missing_ok=True)
        outcome["seconds"] = time.monotonic() - started
        write_json(report, outcome)
    return outcome


def prompt_templates(root):
    source = root / "endless-terminals/generator/sample_solutions.py"
    tree = ast.parse(source.read_text(), filename=str(source))
    values = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or not isinstance(node.targets[0], ast.Name):
            continue
        name = node.targets[0].id
        if name == "SYSTEM_MESSAGE":
            values[name] = ast.literal_eval(node.value.func.value).strip()
        if name == "USER_TEMPLATE":
            values[name] = ast.literal_eval(node.value)
    return values["SYSTEM_MESSAGE"], values["USER_TEMPLATE"]


def publish(root, results, model):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    data = root / "data"
    data.mkdir(exist_ok=True)
    final_split = data / "split.json"
    if final_split.exists():
        raise FileExistsError(f"Split is already frozen at {final_split}")
    system, user = prompt_templates(root)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    by_id = {}
    for item in results:
        if item["status"] != "qualified":
            continue
        task_id = item["task_id"]
        task_json = root / "public-tasks" / task_id / "environment/task.json"
        description = json.loads(task_json.read_text())["description"]
        prompt = [{"role": "system", "content": system},
                  {"role": "user", "content": user.format(task_description=description)}]
        length = len(tokenizer.apply_chat_template(
            prompt, add_generation_prompt=True, tokenize=True, return_dict=False,
        ))
        if length > 1536:
            item.update(status="excluded", phase="prompt_length", prompt_tokens=length)
            continue
        # The paths are environment metadata and are separate from prompt text.
        task_path = str(root / "tasks" / task_id)
        by_id[task_id] = {
            "task_id": task_id, "data_source": "endless", "env_class": "endless", "prompt": prompt,
            "reward_spec": {"method": "rule", "ground_truth": task_path},
            "extra_info": {"task_dir": task_path, "max_time": 300},
        }
    ids = sorted(by_id)
    if len(ids) < 208:
        raise RuntimeError(f"Need at least 208 qualified prompts, found {len(ids)}")
    random.Random(42).shuffle(ids)
    splits = {"train": ids[:-192], "validation": ids[-192:]}
    for name, members in splits.items():
        output = data / f"{name}.parquet"
        temporary = output.with_suffix(".tmp")
        pq.write_table(pa.Table.from_pylist([by_id[task_id] for task_id in members]), temporary)
        temporary.replace(output)
    write_json(data / "build_results.json", results)
    write_json(final_split, {"seed": 42, "dataset_revision": REVISION, **splits,
                             "parquet_sha256": {name: sha256(data / f"{name}.parquet") for name in splits}})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--inventory", action="store_true")
    parser.add_argument("--ubuntu", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--pilot", type=int, default=0)
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    records = inventory(root)
    if args.inventory:
        print(json.dumps({"dataset_revision": REVISION, "tasks": records}, indent=2))
        return
    if args.ubuntu is None or args.model is None or not args.ubuntu.is_file() or args.workers < 1:
        parser.error("building requires an existing --ubuntu SIF, --model and a positive --workers")
    if not shutil.which("apptainer"):
        parser.error("apptainer is required")
    if not args.pilot and (root / "data/split.json").exists():
        parser.error("the canonical split already exists")
    (root / "build").mkdir(exist_ok=True)
    (root / "tasks").mkdir(exist_ok=True, mode=0o700)
    results = []
    ids = []
    for task_id, record in records.items():
        if "exclusion" in record or "missing_files" in record:
            results.append({"task_id": task_id, "status": "excluded", **record})
        else:
            ids.append(task_id)
    if args.pilot:
        ids = random.Random(42).sample(ids, args.pilot)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(qualify, root, task_id, args.ubuntu.resolve(), args.retry_failed) for task_id in ids]
        for future in as_completed(futures):
            outcome = future.result()
            results.append(outcome)
            print(outcome["task_id"], outcome["status"], outcome.get("phase"), flush=True)
    results.sort(key=lambda outcome: outcome["task_id"])
    if args.pilot or args.build_only:
        report_name = "pilot.json" if args.pilot else "batch.json"
        write_json(root / "build" / report_name, results)
    else:
        publish(root, results, args.model)
    print("Qualified", sum(record["status"] == "qualified" for record in results), "of", len(ids))


if __name__ == "__main__":
    main()
