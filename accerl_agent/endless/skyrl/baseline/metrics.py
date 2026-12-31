"""Per-trajectory metrics and restart-safe, step-indexed training totals."""
from contextvars import ContextVar
import json
from pathlib import Path
import time

import numpy as np
from skyrl_train.generators.skyrl_gym_generator import SkyRLGymGenerator

from prepare import write_json
from terminal_env import instance_peak, reset_instance_peak

ACTIVE_EPISODES = ContextVar("endless_episodes")
CUMULATIVE = ("environment_interactions", "generated_tokens", "train_tokens", "active_seconds", "episodes")


class TracedGenerator(SkyRLGymGenerator):
    def __init__(self, *args, trace_dir, **kwargs):
        super().__init__(*args, **kwargs)
        self.trace_dir = trace_dir

    async def agent_loop(self, prompt, env_class, env_extras, max_tokens, max_input_length, **kwargs):
        started = time.monotonic()
        output = await super().agent_loop(prompt, env_class, env_extras, max_tokens, max_input_length, **kwargs)
        trajectory = kwargs.get("trajectory_id")
        ACTIVE_EPISODES.get().append({
            "task_id": env_extras["task_id"],
            "sample": trajectory.repetition_id if trajectory else 0,
            "seconds": time.monotonic() - started,
            "generated_tokens": sum(output.loss_mask),
            "stop_reason": output.stop_reason,
            **output.env_metrics,
        })
        return output

    async def generate(self, input_batch, disable_tqdm=False):
        reset_instance_peak()
        episodes = []
        token = ACTIVE_EPISODES.set(episodes)
        try:
            result = await super().generate(input_batch, disable_tqdm)
        finally:
            ACTIVE_EPISODES.reset(token)
        metadata = input_batch["batch_metadata"]
        step = metadata.global_step if metadata.global_step is not None else 0
        phase = metadata.training_phase
        path = self.trace_dir / f"{phase}-{step:06d}.json"
        duration = np.array([episode["seconds"] for episode in episodes])
        last_finish = float(duration.max())
        for episode in episodes:
            episode["sync_wait_seconds"] = max(0.0, last_finish - episode["seconds"])
        write_json(path, sorted(episodes, key=lambda episode: (episode["task_id"], episode["sample"])))
        values = {
            "episodes": len(episodes),
            "peak_running_instances": instance_peak(),
            "generated_tokens": sum(item["generated_tokens"] for item in episodes),
            "environment_interactions": sum(item["environment_interactions"] for item in episodes),
            "mean_turns": float(np.mean([item["turns"] for item in episodes])),
            "environment_seconds": sum(item["environment_seconds"] for item in episodes),
            "mean_episode_sync_wait_seconds": float(np.mean([item["sync_wait_seconds"] for item in episodes])),
            "episode_s_max": last_finish,
        }
        values.update({f"episode_s_p{p}": float(np.percentile(duration, p)) for p in (50, 90, 95, 99)})
        result["rollout_metrics"].update({f"benchmark/{key}": value for key, value in values.items()})
        return result


class StepTracker:
    def __init__(self, native, run):
        self.native = native
        self.directory = Path(run) / "steps"
        self.directory.mkdir(exist_ok=True)
        self.totals = None

    def log(self, data, step, commit=False):
        if "trainer/global_step" in data:
            if self.totals is None:
                self.totals = dict.fromkeys(CUMULATIVE, 0)
                for path in sorted(self.directory.glob("*.json")):
                    if int(path.stem) >= step:
                        continue
                    previous = json.loads(path.read_text())
                    for key in CUMULATIVE:
                        self.totals[key] += previous[f"benchmark/{key}"]
            seconds = data["timing/step"] + data.get("timing/eval", 0.0)
            rollout = data["timing/generate"]
            training = data["timing/train_critic_and_policy"]
            data.update({
                "benchmark/active_seconds": seconds,
                "benchmark/rollout_tokens_per_s": data["benchmark/generated_tokens"] / rollout,
                "benchmark/train_tokens_per_s": data["benchmark/train_tokens"] / training,
                "benchmark/e2e_tokens_per_s": data["benchmark/generated_tokens"] / seconds,
                "benchmark/rollout_episodes_per_s": data["benchmark/episodes"] / rollout,
                "benchmark/episodes_per_s": data["benchmark/episodes"] / seconds,
            })
            for key in CUMULATIVE:
                self.totals[key] += data[f"benchmark/{key}"]
                data[f"benchmark/cumulative_{key}"] = self.totals[key]
            write_json(self.directory / f"{step:06d}.json", {key: float(value) for key, value in data.items()})
        self.native.log(data, step=step, commit=commit)
