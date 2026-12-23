"""Episode accounting and durable commits at drained checkpoint boundaries."""

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import random
import shutil
import tempfile


EPISODES_PER_STEP = 256
CHECKPOINT_INTERVAL = 2560
VALIDATION_INTERVAL = 12800
FULL_BUDGET = 140800
SAMPLES_PER_PROMPT = 16
PROMPTS_PER_STEP = 16


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(data, file, indent=2, sort_keys=True, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)
    sync_dir(path.parent)


def sync_dir(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@dataclass
class Progress:
    completed: int = 0
    accepted: int = 0
    failed: int = 0
    timed_out: int = 0
    discarded: int = 0
    generated_tokens: int = 0
    sampled_tokens: int = 0
    environment_interactions: int = 0
    train_tokens: int = 0
    train_loss_tokens: int = 0
    train_uses: int = 0
    optimizer_step: int = 0
    policy_version: int = 0
    training_seconds: float = 0.0
    weight_sync_seconds: float = 0.0
    checkpoint_seconds: float = 0.0
    validation_seconds: float = 0.0
    initialization_seconds: float = 0.0
    active_seconds: float = 0.0
    elapsed_seconds: float = 0.0
    trained_ids: set = field(default_factory=set)

    def to_json(self):
        return dict(vars(self), trained_ids=sorted(self.trained_ids))

    @classmethod
    def from_json(cls, data):
        return cls(**dict(data, trained_ids=set(data["trained_ids"])))


class EpisodeSequence:
    """Index the frozen prompt stream by the committed episode cursor."""

    def __init__(self, tasks, seed):
        if len(tasks) < PROMPTS_PER_STEP or len(tasks) != len(set(tasks)):
            raise ValueError("Expected a unique frozen training manifest")
        self.tasks = tuple(tasks)
        self.seed = seed
        self.prompts_per_epoch = len(self.tasks) // PROMPTS_PER_STEP * PROMPTS_PER_STEP
        self.epoch = None
        self.order = []

    def task(self, episode):
        epoch, offset = divmod(episode // SAMPLES_PER_PROMPT, self.prompts_per_epoch)
        if epoch != self.epoch:
            self.order = list(self.tasks)
            random.Random(self.seed + epoch).shuffle(self.order)
            self.epoch = epoch
        return self.order[offset]


def checkpoint_name(episodes):
    return f"episodes-{episodes:06d}"


def read_checkpoint(path):
    path = Path(path)
    manifest = json.loads((path / "complete.json").read_text())
    expected = checkpoint_name(manifest["progress"]["completed"])
    if manifest["version"] != 1 or path.name != expected:
        raise ValueError(f"Unexpected checkpoint format: {path}")
    for name, size in manifest["files"].items():
        file = path / name
        if not file.is_file() or file.stat().st_size != size:
            raise ValueError(f"Checkpoint file missing or has unexpected size: {file}")
    return manifest


def latest_checkpoint(root):
    root = Path(root)
    if not root.exists():
        return None
    for path in sorted(root.glob("episodes-*"), reverse=True):
        if (path / "complete.json").is_file():
            read_checkpoint(path)
            return path
    return None


def commit_checkpoint(stage, destination, progress, identity, keep=3):
    stage, destination = Path(stage), Path(destination)
    files = {str(path.relative_to(stage)): path.stat().st_size for path in stage.rglob("*") if path.is_file()}
    if ("distributed/.metadata" not in files or not any(name.startswith("worker-") for name in files)
            or not any(name.startswith("replay-") for name in files)):
        raise ValueError("The checkpoint is missing model, worker, or replay state")
    for name in files:
        with (stage / name).open("rb") as file:
            os.fsync(file.fileno())
    sync_dir(stage / "distributed")
    write_json(stage / "complete.json", {
        "version": 1, "progress": progress.to_json(), "identity": identity, "files": files,
    })
    stage.rename(destination)
    sync_dir(destination.parent)
    candidates = sorted(
        (path for path in destination.parent.glob("episodes-*") if (path / "complete.json").is_file()),
        reverse=True,
    )
    for old in candidates[keep:]:
        shutil.rmtree(old)
    sync_dir(destination.parent)
