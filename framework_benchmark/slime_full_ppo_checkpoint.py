"""Commit Actor, Critic and rollout state as one resumable PPO checkpoint.

This file is also installed as ``slime.utils.full_ppo_checkpoint``. Keep imports
light so argument validation and checkpoint inspection do not initialize CUDA.
"""

from contextlib import contextmanager
import copy
from functools import wraps
import json
import logging
import os
from pathlib import Path
import re
import shutil
import signal
import tempfile


logger = logging.getLogger(__name__)
_ITERATION = re.compile(r"iter_([0-9]{7,})")
_MANIFEST = "latest_complete.json"


def _enabled(args):
    return bool(getattr(args, "save_full_ppo_checkpoint", False))


def _iteration(value):
    if type(value) is not int or value < 0:
        raise ValueError("A full PPO checkpoint iteration must be a nonnegative integer.")
    return value


def _generation_name(iteration):
    return f"iter_{_iteration(iteration):07d}"


def _validate_format(args):
    if getattr(args, "ckpt_format", None) not in (None, "torch_dist"):
        raise ValueError("Full PPO checkpoints require --ckpt-format torch_dist.")


def _atomic_write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _read_manifest(root, name=_MANIFEST):
    path = Path(root) / name
    try:
        manifest = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"No readable complete PPO checkpoint manifest at {path}. "
            "Legacy shared Actor/Critic checkpoints cannot restore a full PPO run."
        ) from exc
    if not isinstance(manifest, dict) or manifest.get("version") != 1:
        raise ValueError(f"Unsupported complete PPO checkpoint manifest: {path}")
    iteration = _iteration(manifest.get("iteration"))
    if manifest.get("generation") != _generation_name(iteration):
        raise ValueError(f"Invalid complete PPO checkpoint generation in {path}")
    return manifest


def _check_tracker(root, iteration):
    path = Path(root) / "latest_checkpointed_iteration.txt"
    try:
        value = path.read_text().strip()
    except OSError as exc:
        raise ValueError(f"Missing checkpoint completion tracker: {path}") from exc
    if not value.isdecimal() or int(value) != iteration:
        raise ValueError(f"Checkpoint tracker at {path} does not match iteration {iteration}.")


def _validate_role_checkpoint(generation, role, iteration):
    """Check Megatron completion files and referenced shards without loading weights."""
    from torch.distributed.checkpoint import FileSystemReader
    import torch

    role_root = Path(generation) / role
    checkpoint = role_root / _generation_name(iteration)
    if role_root.is_symlink() or checkpoint.is_symlink() or not checkpoint.is_dir():
        raise ValueError(f"Missing local {role} checkpoint: {checkpoint}")
    _check_tracker(role_root, iteration)
    for name in (".metadata", "metadata.json", "common.pt"):
        path = checkpoint / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Incomplete {role} checkpoint: missing {path}")
    try:
        backend = json.loads((checkpoint / "metadata.json").read_text())
        if backend.get("sharded_backend") != "torch_dist":
            raise ValueError("Expected Megatron torch_dist checkpoint metadata.")
        metadata = FileSystemReader(checkpoint).read_metadata()
        entries = metadata.state_dict_metadata
        heads = [value for key, value in entries.items() if key.endswith("output_layer.weight")]
        if len(heads) != 1:
            raise ValueError("Expected exactly one saved output_layer.weight.")
        shape = tuple(heads[0].size)
        if len(shape) != 2 or shape[1] < 1 or (shape[0] != 1 if role == "critic" else shape[0] <= 1):
            raise ValueError(f"Invalid {role} output layer shape: {shape}")
        if not any("optimizer" in key for key in entries):
            raise ValueError("Full checkpoint is missing optimizer state.")
        if not any("rng_state" in key for key in entries):
            raise ValueError("Full checkpoint is missing RNG state.")
        storage = metadata.storage_data
        if not storage:
            raise ValueError("Checkpoint metadata contains no saved shards.")
        for item in storage.values():
            relative = Path(item.relative_path)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Checkpoint shard path escapes its checkpoint directory.")
            shard = checkpoint / relative
            if shard.is_symlink() or not shard.is_file() or shard.stat().st_size < item.offset + item.length:
                raise ValueError(f"Missing or truncated checkpoint shard: {shard}")
        common = torch.load(checkpoint / "common.pt", map_location="cpu", weights_only=False)
        if not isinstance(common, dict) or common.get("iteration") != iteration:
            raise ValueError("Common checkpoint iteration does not match the saved pair.")
        if common.get("opt_param_scheduler") is None:
            raise ValueError("Full checkpoint is missing learning-rate scheduler state.")
        saved_args = common.get("args")
        if saved_args is not None and (
            getattr(saved_args, "no_save_optim", False) or getattr(saved_args, "no_save_rng", False)
        ):
            raise ValueError("Full checkpoint was written without optimizer or RNG state.")
    except (OSError, ValueError, RuntimeError, AttributeError, ImportError, EOFError) as exc:
        raise ValueError(f"Cannot validate complete {role} checkpoint at {checkpoint}: {exc}") from exc
    return {"output_layer_shape": list(shape)}


def validate_full_ppo_checkpoint_args(args):
    """Resolve a committed generation before Slime's ordinary load validation."""
    if not _enabled(args):
        return
    if getattr(args, "train_backend", "megatron") != "megatron" or getattr(args, "advantage_estimator", None) != "ppo":
        raise ValueError("--save-full-ppo-checkpoint requires PPO with the Megatron backend.")
    if not getattr(args, "save", None):
        raise ValueError("--save-full-ppo-checkpoint requires --save.")
    if getattr(args, "no_save_optim", False) or getattr(args, "no_save_rng", False):
        raise ValueError("Full PPO checkpoints require optimizer and RNG saving.")
    _validate_format(args)
    if getattr(args, "release_train", False):
        raise ValueError("Full PPO checkpoints do not support --release-train.")
    limit = getattr(args, "save_total_limit", None)
    if limit is None:
        args.save_total_limit = 1
    elif type(limit) is not int or limit < 1:
        raise ValueError("--save-total-limit must be a positive integer.")
    if getattr(args, "save_retain_interval", None) is not None:
        raise ValueError("Full PPO checkpoint retention cannot use --save-retain-interval.")
    args._full_ppo_save_root = str(Path(args.save).resolve())

    load = getattr(args, "_full_ppo_load_root", None) or getattr(args, "load", None)
    if load is None:
        return
    if any(getattr(args, name, False) for name in ("finetune", "no_load_optim", "no_load_rng")):
        raise ValueError("Full PPO resume cannot use finetune, no-load-optim or no-load-rng.")
    root = Path(load).resolve()
    manifest = _read_manifest(root)
    iteration = manifest["iteration"]
    generation = root / manifest["generation"]
    if generation.is_symlink() or not generation.is_dir():
        raise ValueError(f"Missing complete PPO generation: {generation}")
    _check_tracker(generation, iteration)
    for role in ("actor", "critic"):
        _validate_role_checkpoint(generation, role, iteration)
    if getattr(args, "rollout_global_dataset", True):
        state = generation / "rollout" / f"global_dataset_state_dict_{iteration}.pt"
        if state.is_symlink() or not state.is_file() or state.stat().st_size == 0:
            raise ValueError(f"Missing saved rollout dataset state: {state}")
    start = getattr(args, "start_rollout_id", None)
    if start is not None and start != iteration + 1:
        raise ValueError(f"Full PPO resume requires --start-rollout-id {iteration + 1}.")
    requested_step = getattr(args, "ckpt_step", None)
    if requested_step is not None and requested_step != iteration:
        raise ValueError(f"Full PPO resume requires checkpoint iteration {iteration}.")
    args._full_ppo_load_root = str(root)
    args._full_ppo_iteration = iteration
    args.load = str(generation)
    args.ckpt_step = None
    args.start_rollout_id = iteration + 1


def full_ppo_role_args(args, role):
    if not _enabled(args):
        return args
    if role not in ("actor", "critic"):
        raise ValueError(f"Unknown PPO checkpoint role: {role}")
    if getattr(args, "no_save_optim", False) or getattr(args, "no_save_rng", False):
        raise ValueError("Full PPO role checkpoints require optimizer and RNG saving.")
    _validate_format(args)
    result = copy.deepcopy(args)
    result.save_total_limit = None
    if hasattr(args, "_full_ppo_iteration"):
        if any(getattr(args, name, False) for name in ("finetune", "no_load_optim", "no_load_rng")):
            raise ValueError("Full PPO role resume cannot reset optimizer, RNG or iteration state.")
        requested_step = getattr(args, "ckpt_step", None)
        if requested_step is not None and requested_step != args._full_ppo_iteration:
            raise ValueError("Full PPO role resume must use the committed checkpoint iteration.")
        root = Path(args._full_ppo_load_root)
        result.load = str(root / _generation_name(args._full_ppo_iteration) / role)
        result.ckpt_step = None
        result.finetune = False
        result.no_load_optim = False
        result.no_load_rng = False
    return result


def generation_save_dir(args, role, iteration):
    if role not in ("actor", "critic"):
        raise ValueError(f"Unknown PPO checkpoint role: {role}")
    root = Path(getattr(args, "_full_ppo_save_root", None) or args.save)
    generation = root / _generation_name(iteration)
    role_root = generation / role
    if generation.is_symlink() or role_root.is_symlink():
        raise ValueError("Full PPO checkpoint generations and role directories cannot be symbolic links.")
    return str(role_root)


@contextmanager
def full_ppo_save_context(args, role, iteration):
    """Route only the actual worker save into this generation's role directory."""
    if not _enabled(args):
        yield
        return
    previous_save = args.save
    had_limit = hasattr(args, "save_total_limit")
    previous_limit = getattr(args, "save_total_limit", None)
    args.save = generation_save_dir(args, role, iteration)
    args.save_total_limit = None
    try:
        yield
    finally:
        args.save = previous_save
        if had_limit:
            args.save_total_limit = previous_limit
        else:
            del args.save_total_limit


def _prune_complete_generations(root, iteration, keep_last):
    older = []
    for path in root.iterdir():
        match = _ITERATION.fullmatch(path.name)
        if not match or int(match[1]) >= iteration or path.is_symlink() or not path.is_dir():
            continue
        try:
            manifest = _read_manifest(path, "complete.json")
            if manifest["iteration"] == int(match[1]):
                older.append((int(match[1]), path))
        except ValueError:
            continue
    older.sort(reverse=True)
    for old_iteration, path in older[keep_last - 1:]:
        try:
            shutil.rmtree(path)
            rollout = root / "rollout" / f"global_dataset_state_dict_{old_iteration}.pt"
            if not rollout.is_symlink():
                rollout.unlink(missing_ok=True)
            logger.info("Removed old complete PPO checkpoint %s", path)
        except OSError:
            logger.warning("Could not remove old complete PPO checkpoint %s", path, exc_info=True)


def commit_full_ppo_checkpoint(args, iteration):
    """Publish and then prune only after both role saves and rollout state finish."""
    if not _enabled(args):
        return
    iteration = _iteration(iteration)
    limit = getattr(args, "save_total_limit", None)
    if limit is None:
        limit = 1
    if type(limit) is not int or limit < 1:
        raise ValueError("--save-total-limit must be a positive integer.")
    root = Path(getattr(args, "_full_ppo_save_root", None) or args.save)
    generation = root / _generation_name(iteration)
    if generation.is_symlink() or not generation.is_dir():
        raise ValueError(f"Missing PPO checkpoint generation: {generation}")
    roles = {role: _validate_role_checkpoint(generation, role, iteration) for role in ("actor", "critic")}
    if getattr(args, "rollout_global_dataset", True):
        filename = f"global_dataset_state_dict_{iteration}.pt"
        source = root / "rollout" / filename
        if source.is_symlink() or not source.is_file() or source.stat().st_size == 0:
            raise ValueError(f"Missing saved rollout dataset state: {source}")
        destination = generation / "rollout" / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        # This generation remains unpublished until this copy is durable.
        temporary = None
        try:
            with source.open("rb") as input_stream, tempfile.NamedTemporaryFile(
                mode="wb", dir=destination.parent, prefix=f".{filename}.", delete=False,
            ) as output_stream:
                temporary = Path(output_stream.name)
                shutil.copyfileobj(input_stream, output_stream)
                output_stream.flush()
                os.fsync(output_stream.fileno())
            os.replace(temporary, destination)
            temporary = None
            descriptor = os.open(destination.parent, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    manifest = {"version": 1, "iteration": iteration, "generation": generation.name, "roles": roles}
    content = json.dumps(manifest, indent=2) + "\n"
    _atomic_write(generation / "latest_checkpointed_iteration.txt", f"{iteration}\n")
    _atomic_write(generation / "complete.json", content)
    _atomic_write(root / _MANIFEST, content)
    _atomic_write(root / "latest_checkpointed_iteration.txt", f"{iteration}\n")
    _prune_complete_generations(root, iteration, limit)
    logger.info("Committed complete PPO checkpoint %s; next rollout is %s", generation, iteration + 1)
    return manifest


def handle_checkpoint_signals(train_function):
    """Turn graceful stop signals into a request to save a complete rollout."""
    @wraps(train_function)
    def wrapped(args, *positional, **keywords):
        if not _enabled(args):
            return train_function(args, *positional, **keywords)
        args._full_ppo_stop_requested = False
        previous = {}

        def request_stop(signum, frame):
            if not args._full_ppo_stop_requested:
                print(f"Received {signal.Signals(signum).name}; saving a complete PPO checkpoint after the current rollout.", flush=True)
            args._full_ppo_stop_requested = True

        try:
            for signum in (signal.SIGINT, signal.SIGTERM):
                previous[signum] = signal.signal(signum, request_stop)
            return train_function(args, *positional, **keywords)
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)

    return wrapped
