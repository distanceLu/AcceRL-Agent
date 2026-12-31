"""Inspect trusted native checkpoints and check the resumed prompt stream."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics

from omegaconf import OmegaConf
import torch
from transformers import AutoTokenizer
from skyrl_train.dataset import PromptDataset
from skyrl_train.utils.trainer_utils import build_dataloader

from prepare import write_json

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text())


def inspect_checkpoint(path, expected_step):
    state = torch.load(path / "trainer_state.pt", map_location="cpu", weights_only=False)
    if state["global_step"] != expected_step:
        raise ValueError("Incorrect checkpoint rollout index")
    schedulers = {}
    for role in ("policy", "critic"):
        for rank in range(4):
            for prefix in ("model", "optim", "extra_state"):
                component = path / role / f"{prefix}_world_size_4_rank_{rank}.pt"
                if component.stat().st_size <= 0:
                    raise ValueError(f"Empty checkpoint component {component}")
            extras_path = path / role / f"extra_state_world_size_4_rank_{rank}.pt"
            extras = torch.load(extras_path, map_location="cpu", weights_only=False)
            if not extras["lr_scheduler"] or not extras["rng"]:
                raise ValueError(f"Missing scheduler or RNG state for {role} / {rank}")
            schedulers[f"{role}/{rank}"] = extras["lr_scheduler"]["last_epoch"]
    data = torch.load(path / "data.pt", map_location="cpu", weights_only=False)
    return schedulers, data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pilot_dir", type=Path)
    args = parser.parse_args()
    run = args.pilot_dir.resolve()
    cfg = OmegaConf.load(run / "resolved.yaml")
    ckpt = run / "checkpoints"
    first, data = inspect_checkpoint(ckpt / "global_step_10", 10)
    second, _ = inspect_checkpoint(ckpt / "global_step_11", 11)
    for role, updates in (("policy", 2), ("critic", 4)):
        for rank in range(4):
            key = f"{role}/{rank}"
            if second[key] - first[key] != updates:
                raise ValueError(f"Scheduler update count is wrong for {key}")
    logs = (run / "console.log").read_text()
    required = ("Successfully loaded dataloader state", "Successfully loaded policy checkpoint",
                "Successfully loaded critic checkpoint", "Successfully loaded complete checkpoint state from global_step_10")
    if not all(message in logs for message in required):
        raise ValueError("Native checkpoint restoration events are missing")
    tokenizer = AutoTokenizer.from_pretrained(cfg.trainer.policy.model.path, local_files_only=True)
    dataset = PromptDataset(cfg.data.train_data, tokenizer, cfg.trainer.max_prompt_length)
    loader = build_dataloader(cfg, dataset, is_train=True)
    loader.load_state_dict(data)
    resumed_prompts = next(iter(loader))
    expected = Counter({record["env_extras"]["task_id"]: 16 for record in resumed_prompts})
    traces = read_json(run / "episodes/train-000011.json")
    if Counter(item["task_id"] for item in traces) != expected:
        raise ValueError("Resumed rollout prompts differ from the saved loader cursor")
    pilot = [read_json(run / "steps" / f"{step:06d}.json") for step in range(1, 11)]
    if any(item["benchmark/episodes"] != 256 for item in pilot):
        raise ValueError("Invalid rollout size")
    metrics = ("policy/policy_loss", "critic/critic_loss", "policy/grad_norm",
               "critic/grad_norm", "policy/approx_kl_old_new", "policy/loss_metrics/clip_ratio",
               "loss/avg_final_rewards")
    for step, item in enumerate(pilot, start=1):
        if not all(math.isfinite(item[name]) for name in metrics):
            raise ValueError(f"Non-finite PPO metrics at rollout step {step}")
    wall = [item["benchmark/active_seconds"] for item in pilot]
    checkpoint_bytes = sum(file.stat().st_size for file in (ckpt / "global_step_10").rglob("*") if file.is_file())
    report = {
        "restored_from_step": 10,
        "completed_step": 11,
        "matching_resumed_prompt_ids": sorted(expected),
        "actor_critic_scheduler_steps_before": first,
        "actor_critic_scheduler_steps_after": second,
        "median_pilot_wall_seconds": statistics.median(wall),
        "mean_pilot_wall_seconds": statistics.mean(wall),
        "projected_550_training_hours_excluding_eval": 550 * statistics.mean(wall) / 3600,
        "single_checkpoint_bytes": checkpoint_bytes,
        "rolling_checkpoint_peak_bytes": 4 * checkpoint_bytes,
    }
    write_json(ROOT / "preflight/pilot-resume.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
