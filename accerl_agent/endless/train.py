"""Train and evaluate AcceRL-Full on the frozen Endless Terminals benchmark."""

import argparse
import asyncio
import csv
import fcntl
import hashlib
import json
import math
from pathlib import Path
import shutil
import signal
import tempfile
import time

from accerl_agent.endless.environment import EpisodeError, open_worker, smoke, trajectory_sample
from accerl_agent.endless.state import (
    CHECKPOINT_INTERVAL, EPISODES_PER_STEP, FULL_BUDGET, VALIDATION_INTERVAL,
    EpisodeSequence, Progress, checkpoint_name, commit_checkpoint, latest_checkpoint,
    read_checkpoint, write_json,
)


def training_arguments(config):
    from accerl_agent.agent_textworld import parse_args

    max_length = config["max_input_length"] + config["max_generate_length"]
    max_updates = FULL_BUDGET * config["replay_target_uses"] // config["train_batch_size"] + 1
    flags = {
        "model-path": config["model"], "dtype": "bfloat16",
        "max-length": max_length, "train-token-budget": config["train_token_budget"],
        "train-max-sequences-per-pack": config["max_sequences_per_pack"],
        "fsdp-world-size": config["trainer_ranks"], "train-ep-size": 1,
        "infer-size": 1, "infer-tp-size": 1, "vllm-max-model-len": max_length,
        "vllm-max-num-seqs": config["concurrency"],
        "vllm-max-num-batched-tokens": config["train_token_budget"],
        "infer-temperature": 0.6, "infer-top-p": 1.0,
        "global-batch-size": config["train_batch_size"], "max-steps": max_updates,
        "replay-capacity": config["replay_capacity_per_rank"], "replay-sample-timeout-seconds": 90,
        "sync-every-optimizer-steps": config["sync_every_updates"],
        "learning-rate": config["learning_rate"], "lr-warmup-steps": config.get("lr_warmup_steps", 0),
        "weight-decay": config.get("weight_decay", 0.0),
        "seed": config["seed"], "rl-algorithm": "ppo", "ppo-gae-mode": "jit",
        "gae-gamma": 1.0, "gae-lambda": 1.0, "ppo-advantage-normalization": "ema_zscore",
        "ppo-advantage-ema-beta": config["ema_beta"], "clip-mode": "gipo",
        "gipo-sigma": config["gipo_sigma"], "value-loss-coef": config["value_loss_coef"],
        "old-new-kl-coef": 0.0,
    }
    argv = ["--gradient-checkpointing"]
    for key, value in flags.items():
        argv.extend([f"--{key}", str(value)])
    args = parse_args(argv, require_textworld=False)
    args.infer_expert_parallel = False
    args.max_grad_norm = config["max_grad_norm"]
    args.value_head_learning_rate = config.get("value_head_learning_rate", args.learning_rate)
    args.lr_scheduler = config.get("lr_scheduler", "cosine")
    if args.lr_scheduler not in ("cosine", "constant_with_warmup"):
        raise ValueError(f"Unknown Endless learning rate scheduler: {args.lr_scheduler}")
    if args.value_head_learning_rate < 0 or args.lr_warmup_steps < 0 or args.weight_decay < 0:
        raise ValueError("Learning rates, warmup steps, and weight decay must be nonnegative")
    return args


def rate(numerator, seconds):
    return numerator / seconds if seconds > 0 else 0.0


def percentiles(values):
    if not values:
        return {}
    values = sorted(values)
    return {key: values[max(0, math.ceil(quantile * len(values)) - 1)]
            for key, quantile in (("p50", .5), ("p90", .9), ("p95", .95), ("p99", .99), ("max", 1))}


class FullRun:
    def __init__(self, cli, config, writer, ray):
        self.cli, self.config, self.writer, self.ray = cli, config, writer, ray
        self.directory = cli.run_dir
        self.args = training_arguments(config)
        self.progress = Progress()
        self.workers, self.buffers = [], []
        self.inference = None
        self.buffer_sizes = [0] * self.args.fsdp_world_size
        self.stop_requested = False
        self.worker = None
        self.clock = time.monotonic()

    async def initialize(self, checkpoint):
        from accerl_agent.agent_textworld import find_open_port, get_local_ip
        from accerl_agent.endless.workers import EndlessInferenceActor, EndlessReplayBuffer, EndlessTrainWorker

        rank_count = self.args.fsdp_world_size
        remote_replay = self.ray.remote(num_cpus=0)(EndlessReplayBuffer)
        self.buffers = [
            remote_replay.remote(self.args.replay_capacity, rank, self.args.seed)
            for rank in range(rank_count)
        ]
        address, port = get_local_ip(), find_open_port()
        remote_trainer = self.ray.remote(num_cpus=1, num_gpus=1)(EndlessTrainWorker)
        self.workers = [
            remote_trainer.remote(self.args, rank, rank_count, address, port, self.buffers[rank])
            for rank in range(rank_count)
        ]
        await asyncio.gather(*(worker.get_rank.remote() for worker in self.workers))
        if checkpoint is not None:
            results = await asyncio.gather(*(
                [worker.restore_training_state.remote(str(checkpoint)) for worker in self.workers]
                + [buffer.restore.remote(str(checkpoint)) for buffer in self.buffers]
            ))
            if any(row["optimizer_step"] != self.progress.optimizer_step for row in results[:rank_count]):
                raise RuntimeError("Checkpoint optimizer step differs across training ranks")
            self.buffer_sizes = [row["size"] for row in results[rank_count:]]
            write_json(self.directory / "resume-verification.json", dict(
                checkpoint=str(checkpoint), completed=self.progress.completed,
                policy_version=self.progress.policy_version, recovered=results,
                next_episode=self.progress.completed,
                next_task=self.sequence.task(self.progress.completed),
            ))
        remote_inference = self.ray.remote(num_cpus=1, num_gpus=1)(EndlessInferenceActor)
        dtype = await self.workers[0].get_compute_dtype_name.remote()
        self.inference = remote_inference.remote(self.args, dtype)
        address, port = await self.workers[0].setup_transfer_endpoint.remote()
        await asyncio.gather(
            self.workers[0].init_weight_transfer_group.remote(2),
            self.inference.init_weight_transfer_engine.remote(
                master_address=address, master_port=port, transfer_world_size=2,
            ),
        )
        await self.inference.restore_policy_version.remote(self.progress.policy_version)
        await self.sync(increment=False)

    async def sync(self, *, increment=True):
        from accerl_agent.agent_textworld import sync_weights_to_vllm

        start = time.monotonic()
        await self.inference.pause_and_wait_idle.remote()
        await asyncio.to_thread(
            lambda: asyncio.run(sync_weights_to_vllm(self.inference, self.workers, 2, packed=True))
        )
        version = await self.inference.resume_generation.remote(increment_version=increment)
        if version != self.progress.policy_version + int(increment):
            raise RuntimeError("Unexpected published policy version")
        self.progress.policy_version = version
        self.progress.weight_sync_seconds += time.monotonic() - start

    async def generate(self, message):
        episode = message["episode"]
        if episode is None:
            # Validation shares the already synchronized actor and the exact
            # SkyRL evaluator. Use prompt-derived seeds independent of arrival order.
            prompt_digest = hashlib.blake2b(
                json.dumps(message["ids"], separators=(",", ":")).encode(), digest_size=8,
            ).digest()
            seed = int.from_bytes(prompt_digest, "little") % (2**63)
        else:
            seed = self.config["seed"] + episode * 32 + message["turn"]
        return await self.inference.generate_turn.remote(message["ids"], message["max_tokens"], seed)

    async def optimize(self, updates, *, record=True):
        start = time.monotonic()
        results = await asyncio.gather(*(
            worker.train_until_next_sync.remote(updates, self.progress.policy_version)
            for worker in self.workers
        ))
        elapsed = time.monotonic() - start
        measured = results[0]
        if measured["optimizer_steps_run"] != updates:
            raise RuntimeError(f"Only {measured['optimizer_steps_run']} of {updates} optimizer updates completed")
        progress = self.progress
        progress.optimizer_step = measured["optimizer_step"]
        progress.training_seconds += elapsed
        progress.train_tokens += measured["committed_input_tokens"]
        progress.train_loss_tokens += measured["committed_loss_tokens"]
        uses = [episode for batch in results for episode in batch["committed_episode_ids"]]
        progress.train_uses += len(uses)
        progress.trained_ids.update(uses)
        metrics = dict(measured)
        metrics.pop("committed_episode_ids")
        metrics["seconds"] = elapsed
        metrics["training_tokens_per_second"] = rate(measured["committed_input_tokens"], elapsed)
        metrics["cumulative_unique_episodes"] = len(progress.trained_ids)
        metrics["cumulative_reused_episode_uses"] = progress.train_uses - len(progress.trained_ids)
        if not record:
            return metrics
        write_json(self.directory / "optimizer" / f"{progress.optimizer_step:06d}.json", metrics)
        for key, value in metrics.items():
            if isinstance(value, (float, int)):
                self.writer.add_scalar(f"optimizer/{key}", value, progress.optimizer_step)
        for row in results:
            for key in ("peak_allocated_bytes", "peak_reserved_bytes"):
                self.writer.add_scalar(f"gpu/rank_{row['rank']}/{key}", row[key], progress.optimizer_step)

    async def accept(self, episode, task_id, result, seconds, error=None):
        progress = self.progress
        failure = error is not None
        payload = result or {}
        env = payload.get("env_metrics", {})
        failed_env = failure or payload.get("failed_init") or env.get("instance_lost")
        sample = trajectory_sample(episode, result, self.args.max_length) if result is not None else None
        if sample is not None and not failed_env:
            rank = progress.accepted % len(self.buffers)
            self.buffer_sizes[rank] = await self.buffers[rank].add_samples.remote([sample])
            progress.accepted += 1
        else:
            progress.discarded += 1
        reward = sum(payload.get("reward", [])) if payload else 0.0
        if reward not in (0.0, 1.0):
            raise ValueError("Endless reported a non-binary terminal reward")
        progress.completed += 1
        progress.failed += bool(failed_env)
        progress.timed_out += bool(payload.get("timed_out"))
        progress.generated_tokens += sum(payload.get("loss_mask", []))
        progress.sampled_tokens += payload.get("sampled_tokens", 0)
        progress.environment_interactions += env.get("environment_interactions", 0)
        if progress.completed % 16 == 0:
            write_json(self.directory / "live.json", dict(
                completed=progress.completed, accepted=progress.accepted, failed=progress.failed,
                timed_out=progress.timed_out, discarded=progress.discarded,
                optimizer_step=progress.optimizer_step, policy_version=progress.policy_version,
                train_uses=progress.train_uses, generated_tokens=progress.generated_tokens,
                updated_at_unix=time.time(),
            ))
        return dict(episode=episode, task_id=task_id, reward=reward, seconds=seconds,
                    accepted=sample is not None and not failed_env, env_failure=bool(failed_env),
                    timed_out=bool(payload.get("timed_out")), error=error,
                    generated_tokens=sum(payload.get("loss_mask", [])),
                    inference_seconds=payload.get("inference_seconds", 0.0),
                    sync_wait_seconds=payload.get("sync_wait_seconds", 0.0),
                    min_policy_version=min(payload["versions"]) if payload.get("versions") else None,
                    max_policy_version=max(payload["versions"]) if payload.get("versions") else None, **env)

    def record_sampling(self, rows, seconds):
        progress = self.progress
        step = progress.completed // EPISODES_PER_STEP
        payload = dict(
            equivalent_step=step, completed=progress.completed, reward=sum(row["reward"] for row in rows) / len(rows),
            rollout_seconds=seconds, episodes_per_second=rate(len(rows), seconds),
            rollout_tokens_per_second=rate(sum(row["generated_tokens"] for row in rows), seconds),
            episode_seconds=percentiles([row["seconds"] for row in rows]),
            turns=percentiles([row.get("turns", 0) for row in rows]),
            generated_tokens=percentiles([row["generated_tokens"] for row in rows]),
            environment_seconds=percentiles([row.get("environment_seconds", 0.0) for row in rows]),
            sync_wait_seconds=percentiles([row["sync_wait_seconds"] for row in rows]),
            progress=progress.to_json(),
        )
        payload["progress"].pop("trained_ids")
        write_json(self.directory / "sampling" / f"{step:04d}.json", dict(payload, episodes=rows))
        for key, value in payload.items():
            if isinstance(value, (float, int)):
                self.writer.add_scalar(f"rollout/{key}", value, step)
            elif key != "progress":
                for percentile, number in value.items():
                    self.writer.add_scalar(f"rollout/{key}/{percentile}", number, step)

    async def sample_until(self, goal):
        pending = set()
        next_episode = self.progress.completed
        rows = []
        started = time.monotonic()

        async def run_one(episode, task):
            start = time.monotonic()
            try:
                payload, seconds = await self.worker.request("episode", task_id=task, episode=episode)
            except EpisodeError as exc:
                if self.worker.generation_error is not None:
                    raise RuntimeError("GPU inference failed") from self.worker.generation_error
                return episode, task, None, time.monotonic() - start, str(exc)
            return episode, task, payload, seconds, None

        try:
            while next_episode < goal or pending:
                while next_episode < goal and len(pending) < self.config["concurrency"]:
                    task_id = self.sequence.task(next_episode)
                    pending.add(asyncio.create_task(run_one(next_episode, task_id)))
                    next_episode += 1
                if pending:
                    done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                    for job in done:
                        rows.append(await self.accept(*job.result()))
                        if self.progress.completed % EPISODES_PER_STEP == 0:
                            now = time.monotonic()
                            self.record_sampling(rows, now - started)
                            rows, started = [], now
            if self.progress.completed != goal:
                raise RuntimeError("Endless checkpoint window did not drain exactly")
        finally:
            for job in pending:
                job.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    async def train_overlapping(self, goal):
        sampling = asyncio.create_task(self.sample_until(goal))
        last_published = self.progress.optimizer_step
        try:
            while True:
                finished = sampling.done()
                if finished:
                    await sampling
                available = self.progress.accepted * self.config["replay_target_uses"]
                due = (available - self.progress.train_uses) // self.config["train_batch_size"]
                if due > 0 and min(self.buffer_sizes) >= self.args.min_replay_size_per_rank:
                    await self.optimize(min(due, self.config["sync_every_updates"]))
                    await self.sync()
                    last_published = self.progress.optimizer_step
                elif finished:
                    break
                else:
                    await asyncio.sleep(.25)
        finally:
            if not sampling.done():
                sampling.cancel()
            await asyncio.gather(sampling, return_exceptions=True)
        if last_published != self.progress.optimizer_step:
            raise RuntimeError("Checkpoint policy has unpublished updates")
        if not self.progress.optimizer_step:
            raise RuntimeError("Rollout did not produce enough usable samples for an optimizer update")
        if rate(self.progress.failed, self.progress.completed) > self.config["max_environment_failure_fraction"]:
            raise RuntimeError("Endless environment failure rate exceeded the pressure-test limit")

    def update_clock(self, *, validation=False):
        now = time.monotonic()
        seconds = now - self.clock
        self.clock = now
        self.progress.elapsed_seconds += seconds
        if validation:
            self.progress.validation_seconds += seconds
        else:
            self.progress.active_seconds += seconds
        return seconds

    async def save(self, identity):
        start = time.monotonic()
        root = self.directory / "checkpoints"
        root.mkdir(exist_ok=True)
        destination = root / checkpoint_name(self.progress.completed)
        if destination.exists():
            raise FileExistsError(destination)
        stage = Path(tempfile.mkdtemp(prefix=".pending-", dir=root))
        await asyncio.gather(*(
            [worker.save_training_state.remote(str(stage)) for worker in self.workers]
            + [buffer.save.remote(str(stage)) for buffer in self.buffers]
        ))
        self.progress.checkpoint_seconds += time.monotonic() - start
        self.update_clock()
        await asyncio.to_thread(commit_checkpoint, stage, destination, self.progress, identity)
        print(f"[checkpoint] saved {destination}", flush=True)
        return destination

    async def validate(self, *, final=False):
        step = self.progress.completed // EPISODES_PER_STEP
        destination = self.directory / "exports" / checkpoint_name(self.progress.completed)
        path = destination / "validation.json"
        if path.is_file():
            return json.loads(path.read_text())["validation_seconds"]
        if self.cli.pressure:
            raise RuntimeError("Validation is not part of the pressure test")
        destination.mkdir(parents=True, exist_ok=True)
        policy = destination / "policy"
        if not policy.is_dir():
            stage = Path(tempfile.mkdtemp(prefix=".hf-", dir=destination))
            await asyncio.gather(*(worker.export_actor.remote(str(stage / "policy")) for worker in self.workers))
            (stage / "policy").rename(policy)
            stage.rmdir()
        self.update_clock()
        result, _ = await self.worker.request("eval", step=step)
        elapsed = self.update_clock(validation=True)
        payload = dict(
            metrics=result, equivalent_step=step, final=final, validation_seconds=elapsed,
            policy_version=self.progress.policy_version, completed=self.progress.completed,
            validation_size=len(self.worker.manifest["validation"]), export=str(policy),
            generated_tokens=self.progress.generated_tokens, training_tokens=self.progress.train_tokens,
            wall_seconds=self.progress.elapsed_seconds, active_seconds=self.progress.active_seconds,
        )
        write_json(path, payload)
        for name, value in result.items():
            self.writer.add_scalar(name, value, step)
        self.writer.add_scalar("eval/seconds", elapsed, step)
        self.writer.flush()
        print(f"[validation] step={step} pass@1={result['eval/all/pass_at_1']:.4f} seconds={elapsed:.1f}", flush=True)
        return elapsed

    def record_boundary(self, *, wall_boundary_seconds):
        progress = self.progress
        step = progress.completed // EPISODES_PER_STEP
        payload = progress.to_json()
        payload.pop("trained_ids")
        estimate = progress.initialization_seconds + rate(
            max(0, progress.active_seconds - progress.initialization_seconds) * FULL_BUDGET,
            progress.completed,
        )
        payload.update(
            equivalent_step=step,
            unique_training_episodes=len(progress.trained_ids),
            replay_uses=progress.train_uses - len(progress.trained_ids),
            end_to_end_tokens_per_second=rate(progress.generated_tokens, progress.active_seconds),
            end_to_end_episodes_per_second=rate(progress.completed, progress.active_seconds),
            boundary_seconds=wall_boundary_seconds,
            estimated_full_training_seconds=estimate,
            disk_free_bytes=shutil.disk_usage(self.directory).free,
        )
        checkpoint = self.directory / "checkpoints" / checkpoint_name(progress.completed)
        if (checkpoint / "complete.json").is_file():
            checkpoint_bytes = sum(read_checkpoint(checkpoint)["files"].values())
            model_index = Path(self.config["model"]) / "model.safetensors.index.json"
            export_bytes = json.loads(model_index.read_text())["metadata"]["total_size"]
            payload["checkpoint_bytes"] = checkpoint_bytes
            payload["estimated_formal_peak_artifact_bytes"] = (
                4 * checkpoint_bytes + FULL_BUDGET // VALIDATION_INTERVAL * export_bytes
            )
        write_json(self.directory / "boundaries" / f"{step:04d}.json", payload)
        for name, value in payload.items():
            self.writer.add_scalar(f"benchmark/{name}", value, step)
        gpu_path = self.directory / "gpu.csv"
        if gpu_path.is_file():
            observed = {}
            with gpu_path.open() as file:
                for row in csv.reader(file):
                    memory_field = row[2].split() if len(row) >= 5 else []
                    if memory_field and memory_field[0].isdigit():
                        device = row[1].strip()
                        memory = int(memory_field[0])
                        utilization = row[3].strip().rstrip(" %")
                        state = observed.setdefault(device, dict(peak_memory_mib=0, utilization=[]))
                        state["peak_memory_mib"] = max(state["peak_memory_mib"], memory)
                        if utilization.isdigit():
                            state["utilization"].append(int(utilization))
            for device, stats in observed.items():
                self.writer.add_scalar(f"gpu/physical_{device}/peak_memory_mib", stats["peak_memory_mib"], step)
                if stats["utilization"]:
                    mean = sum(stats["utilization"]) / len(stats["utilization"])
                    self.writer.add_scalar(f"gpu/physical_{device}/sampled_sm_utilization", mean, step)
        self.writer.flush()

    async def run(self):
        checkpoint = None
        if self.cli.resume == "latest":
            checkpoint = latest_checkpoint(self.directory / "checkpoints")
        elif self.cli.resume:
            checkpoint = Path(self.cli.resume).resolve()
        if self.cli.verify_resume and checkpoint is None:
            raise ValueError("--verify-resume requires a complete checkpoint")
        async with open_worker(
            self.config["skyrl_root"], self.config["model"], self.directory, self.config["concurrency"], self.generate,
        ) as worker:
            self.worker = worker
            config_hash = hashlib.sha256(
                json.dumps(self.config, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            identity = dict(config_sha256=config_hash, parquet_sha256=worker.manifest["hashes"],
                            protocol=worker.manifest.get("protocol"))
            protocol = identity["protocol"]
            if protocol is not None and (
                protocol["max_input_length"] != self.config["max_input_length"]
                or protocol["train_sampling"]["max_generate_length"] != self.config["max_generate_length"]
                or protocol["max_turns"] != 16
            ):
                raise RuntimeError("AcceRL and SkyRL rollout context settings differ")
            self.sequence = EpisodeSequence(worker.manifest["train"], self.config["seed"])
            if checkpoint is not None:
                manifest = read_checkpoint(checkpoint)
                if manifest["identity"] != identity:
                    raise RuntimeError("Frozen experiment configuration or dataset changed across resume")
                self.progress = Progress.from_json(manifest["progress"])
                for path in (self.directory / "exports").glob("episodes-*/validation.json"):
                    result = json.loads(path.read_text())
                    if result["completed"] <= self.progress.completed:
                        self.progress.validation_seconds = max(
                            self.progress.validation_seconds,
                            result["wall_seconds"] - result["active_seconds"],
                        )
                        self.progress.elapsed_seconds = max(self.progress.elapsed_seconds, result["wall_seconds"])
            elif latest_checkpoint(self.directory / "checkpoints") is not None:
                raise ValueError("Run directory already has checkpoints. Use resume or a new path.")
            write_json(self.directory / "experiment.json", dict(config=self.config, **identity))
            await self.initialize(checkpoint)
            self.progress.initialization_seconds += self.update_clock()
            if self.cli.verify_resume:
                previous = self.progress.optimizer_step
                report = await self.optimize(1, record=False)
                proof = self.directory / "resume-verification.json"
                evidence = json.loads(proof.read_text())
                evidence.update(next_update=report, verified=self.progress.optimizer_step == previous + 1)
                write_json(proof, evidence)
                return

            interval = EPISODES_PER_STEP if self.cli.pressure else CHECKPOINT_INTERVAL
            budget = EPISODES_PER_STEP * self.cli.pressure_steps if self.cli.pressure else self.cli.episodes
            if self.progress.completed > budget:
                raise RuntimeError("Checkpoint progress exceeds the requested episode budget")
            if (self.progress.completed and self.progress.completed % VALIDATION_INTERVAL == 0
                    and self.cli.episodes == FULL_BUDGET):
                await self.validate(final=self.progress.completed == FULL_BUDGET)

            while self.progress.completed < budget and not self.stop_requested:
                start = time.monotonic()
                goal = min(budget, (self.progress.completed // interval + 1) * interval)
                await self.train_overlapping(goal)
                self.update_clock()
                if not self.cli.pressure:
                    await self.save(identity)
                final = goal == FULL_BUDGET
                if final or goal % VALIDATION_INTERVAL == 0:
                    await self.validate(final=final)
                self.update_clock()
                self.record_boundary(wall_boundary_seconds=time.monotonic() - start)
                print(f"[endless] completed={goal}/{budget} optimizer_step={self.progress.optimizer_step} "
                      f"accepted={self.progress.accepted} failed={self.progress.failed}", flush=True)

    async def close(self):
        if self.inference is not None:
            try:
                await asyncio.wait_for(self.inference.shutdown.remote(), 30)
            except (TimeoutError, asyncio.TimeoutError, self.ray.exceptions.RayError) as error:
                print(f"[endless] inference shutdown: {error}", flush=True)
        if self.workers:
            try:
                await asyncio.wait_for(asyncio.gather(
                    *(worker.close.remote() for worker in self.workers), return_exceptions=True,
                ), 30)
            except asyncio.TimeoutError:
                pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "train"))
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("full.json"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--episodes", type=int, choices=(CHECKPOINT_INTERVAL, FULL_BUDGET), default=FULL_BUDGET)
    parser.add_argument("--resume", help="'latest' or an explicit trusted complete local checkpoint")
    parser.add_argument("--verify-resume", action="store_true")
    parser.add_argument("--pressure", action="store_true")
    parser.add_argument("--pressure-steps", type=int, choices=(1, 2), default=1)
    parser.add_argument("--concurrency", type=int)
    cli = parser.parse_args()
    config = json.loads(cli.config.read_text())
    if cli.concurrency is not None:
        config["concurrency"] = cli.concurrency
    if (config["trainer_ranks"] != 3 or config["train_batch_size"] % config["trainer_ranks"]
            or config["train_token_budget"] < config["max_input_length"] + config["max_generate_length"]
            or config["concurrency"] < 1):
        parser.error("Full requires three training ranks and packs sized for the complete SkyRL transcript")
    cli.run_dir = cli.run_dir.resolve()
    cli.run_dir.mkdir(parents=True, exist_ok=True)
    with (cli.run_dir / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if cli.mode == "smoke":
            result = asyncio.run(smoke(config["skyrl_root"], config["model"], cli.run_dir))
            write_json(cli.run_dir / "smoke.json", result)
            print(json.dumps(result), flush=True)
            return

        import ray
        import torch
        from torch.utils.tensorboard import SummaryWriter

        if torch.cuda.device_count() != 4:
            raise RuntimeError("Select exactly four allocated H20-3e GPUs")
        if any("H20-3e" not in torch.cuda.get_device_name(index) for index in range(4)):
            raise RuntimeError("Full expects four H20-3e GPUs")
        # The host /tmp partition is shared with other long-running jobs.
        # Keep Ray's Unix socket paths short and put any spill on the data disk.
        ray_temp = tempfile.mkdtemp(prefix="et-ray-", dir="/dev/shm")
        spill = cli.run_dir / "ray-spill"
        spill.mkdir(exist_ok=True)
        try:
            ray.init(address="local", _temp_dir=ray_temp, include_dashboard=False,
                     object_store_memory=4 * 1024**3, object_spilling_directory=str(spill))
            with SummaryWriter(str(cli.run_dir / "tensorboard")) as writer:
                runner = FullRun(cli, config, writer, ray)

                async def train():
                    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, setattr, runner, "stop_requested", True)
                    try:
                        await runner.run()
                    finally:
                        await runner.close()

                asyncio.run(train())
        finally:
            ray.shutdown()
            shutil.rmtree(ray_temp)


if __name__ == "__main__":
    main()
