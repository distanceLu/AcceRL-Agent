"""Run the official synchronous SkyRL PPO trainer or its native evaluator."""
import argparse
import asyncio
import json
import math
import os
from pathlib import Path

import ray
from omegaconf import OmegaConf
from skyrl_gym.envs import register
from skyrl_train.entrypoints.main_base import BasePPOExp, config_dir
from skyrl_train.evaluate import evaluate
from skyrl_train.trainer import RayPPOTrainer
from skyrl_train.utils import initialize_ray, validate_cfg
from skyrl_train.utils.trainer_utils import build_dataloader

from metrics import StepTracker, TracedGenerator
from prepare import EXCLUDED, sha256, write_json

ROOT = Path(__file__).resolve().parents[1]


class EndlessTrainer(RayPPOTrainer):
    def convert_to_training_input(self, generator_output, uids):
        batch = super().convert_to_training_input(generator_output, uids)
        epochs = self.cfg.trainer.update_epochs_per_batch
        self.all_metrics["benchmark/train_tokens"] = int(batch["attention_mask"].sum().item()) * epochs
        self.all_metrics["benchmark/train_loss_tokens"] = int(batch["loss_mask"].sum().item()) * epochs
        return batch

    def export_dir(self):
        return Path(self.cfg.trainer.export_path) / f"global_step_{self.global_step}"

    def save_models(self):
        destination = self.export_dir()
        if (destination / "_actor_complete").is_file():
            return
        destination.mkdir(exist_ok=True, parents=True)
        self.dispatch.save_hf_model("policy", str(destination / "policy"), self.tokenizer)
        (destination / "_actor_complete").touch()

    async def eval(self):
        metrics = await super().eval()
        self.export_dir().mkdir(exist_ok=True, parents=True)
        write_json(self.export_dir() / "validation.json", {key: float(value) for key, value in metrics.items()})
        return metrics

    def load_checkpoints(self):
        step, checkpoint = super().load_checkpoints()
        interval = self.cfg.trainer.hf_save_interval
        if checkpoint and interval > 0 and (step % interval == 0 or step == self.total_training_steps):
            self.global_step = step
            self.save_models()
            if self.cfg.trainer.eval_interval > 0:
                self.cfg.trainer.eval_before_train = not (self.export_dir() / "validation.json").is_file()
        return step, checkpoint


class EndlessExperiment(BasePPOExp):
    def __init__(self, cfg, run_dir, mode, split):
        self.run_dir = Path(run_dir)
        self.mode = mode
        self.split = split
        super().__init__(cfg)

    def get_train_dataset(self):
        if self.mode == "eval":
            return None
        dataset = super().get_train_dataset()
        if len(dataset) != len(self.split["train"]):
            raise ValueError("SkyRL filtered additional training rows")
        return dataset

    def get_eval_dataset(self):
        dataset = super().get_eval_dataset()
        if dataset is not None and len(dataset) != len(self.split["validation"]):
            raise ValueError("SkyRL filtered additional validation rows")
        return dataset

    def get_generator(self, cfg, tokenizer, inference_engine_client):
        trace_dir = self.run_dir / "episodes"
        trace_dir.mkdir(exist_ok=True)
        return TracedGenerator(cfg.generator, cfg.environment.skyrl_gym, inference_engine_client,
                               tokenizer, cfg.trainer.policy.model.path, trace_dir=trace_dir)

    def get_trainer(self, **kwargs):
        return EndlessTrainer(**kwargs)

    def get_tracker(self):
        return StepTracker(super().get_tracker(), self.run_dir)

    async def run_eval(self):
        client = self.get_inference_client()
        generator = self.get_generator(self.cfg, self.tokenizer, client)
        metrics = await evaluate(
            build_dataloader(self.cfg, self.eval_dataset, is_train=False),
            generator, self.cfg, 0, self.tokenizer,
        )
        metrics = {key: float(value) for key, value in metrics.items()}
        self.get_tracker().log(metrics, step=0, commit=True)
        write_json(self.run_dir / "validation.json", metrics)


@ray.remote(num_cpus=1)
def entrypoint(cfg, mode, run_dir, split):
    register(id="endless", entry_point="terminal_env:EndlessEnvironment")
    experiment = EndlessExperiment(cfg, run_dir, mode, split)
    if mode == "eval":
        asyncio.run(experiment.run_eval())
    else:
        experiment.run()


def load_config(args, split):
    official = OmegaConf.load(ROOT / "endless-terminals/train/confs/base_qwen.yaml")
    del official.defaults
    algo = official.trainer.algorithm
    for legacy in ("ppo_loss_type", "use_kl_estimator_k3", "use_abs_kl", "normalize_reward"):
        del algo[legacy]
    cfg = OmegaConf.merge(OmegaConf.load(Path(config_dir) / "ppo_base_config.yaml"),
                          official, OmegaConf.load(ROOT / "baseline/baseline.yaml"))
    cfg.data.train_data = [str(ROOT / "data/train.parquet")]
    cfg.data.val_data = [str(ROOT / "data/validation.parquet")]
    cfg.trainer.policy.model.path = str(args.model.resolve())
    cfg.trainer.critic.model.path = str(args.model.resolve())
    cfg.trainer.run_name = args.run_dir.name
    cfg.trainer.ckpt_path = str(args.run_dir / "checkpoints")
    cfg.trainer.export_path = str(args.run_dir / "exports")
    cfg.trainer.resume_mode = "from_path" if args.checkpoint else "latest"
    cfg.trainer.resume_path = str(args.checkpoint.resolve()) if args.checkpoint else None
    cfg.trainer.max_rollout_steps = 11 if args.mode == "pilot" else 550
    cfg.trainer.stop_after_rollout_step = args.pause_at
    cfg.trainer.epochs = math.ceil(cfg.trainer.max_rollout_steps / (len(split["train"]) // 16))
    if args.mode == "pilot":
        cfg.trainer.eval_interval = -1
        cfg.trainer.hf_save_interval = -1
    elif args.mode == "eval":
        cfg.trainer.placement.colocate_all = False
    return cfg


def validate_split(split):
    train, val = set(split["train"]), set(split["validation"])
    if len(val) != 192 or len(train) < 16 or train & val or (train | val) & EXCLUDED.keys():
        raise ValueError("Invalid frozen task IDs, duplicate or excluded tasks, or incomplete validation set")
    if len(train) != len(split["train"]) or len(val) != len(split["validation"]):
        raise ValueError("Duplicate task IDs")
    for name in ("train", "validation"):
        if sha256(ROOT / "data" / f"{name}.parquet") != split["parquet_sha256"][name]:
            raise ValueError(f"Frozen {name} parquet checksum mismatch")
    for task_id in train | val:
        if not (ROOT / "tasks" / task_id / "container.sif").is_file():
            raise FileNotFoundError(f"SIF missing for {task_id}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("train", "pilot", "eval"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--pause-at", type=int, choices=[10])
    parser.add_argument("--config-only", action="store_true")
    args = parser.parse_args()
    args.run_dir = args.run_dir.resolve()
    if args.pause_at is not None and args.mode != "pilot":
        parser.error("--pause-at is only available for the checkpoint pilot")
    if args.checkpoint and not (args.checkpoint / "data.pt").is_file():
        parser.error("--checkpoint must point to a complete global_step_N checkpoint")
    if not (args.model / "config.json").is_file():
        parser.error("--model must be a local Hugging Face snapshot")
    split = json.loads((ROOT / "data/split.json").read_text())
    validate_split(split)
    cfg = load_config(args, split)
    validate_cfg(cfg)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, args.run_dir / "resolved.yaml", resolve=True)
    if args.config_only:
        return
    os.environ["TENSORBOARD_DIR"] = str(args.run_dir / "tensorboard")
    initialize_ray(cfg)
    try:
        ray.get(entrypoint.remote(cfg, args.mode, args.run_dir, split))
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
