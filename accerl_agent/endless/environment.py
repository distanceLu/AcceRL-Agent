"""Local transport for the locked SkyRL environment and evaluator."""

import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path

from accerl_agent.rl_data import RawPPOSample


class EpisodeError(RuntimeError):
    pass


def skyrl_environment(root, run_dir):
    paths = (root / "baseline", root / "endless-terminals", root / "SkyRL/skyrl-train",
             root / "SkyRL/skyrl-train/skyrl-gym")
    env = dict(os.environ)
    for name in ("APPTAINER_BIND", "APPTAINER_BINDPATH", "SINGULARITY_BIND", "SINGULARITY_BINDPATH"):
        env.pop(name, None)
    for directory in ("apptainer-cache", "apptainer-tmp", "hf"):
        (run_dir / directory).mkdir(parents=True, exist_ok=True)
    env.update(
        PATH=os.pathsep.join((str(root / "runtime/apptainer/bin"), str(root / ".venv/bin"), env["PATH"])),
        PYTHONPATH=os.pathsep.join(map(str, paths)), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
        HF_HOME=str(run_dir / "hf"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        APPTAINER_NO_MOUNT="home,cwd,hostfs,bind-paths",
        APPTAINER_CACHEDIR=str(run_dir / "apptainer-cache"),
        APPTAINER_TMPDIR=str(run_dir / "apptainer-tmp"),
        FLASHINFER_WORKSPACE_BASE=str(run_dir / "hf"),
        TOKENIZERS_PARALLELISM="false", RAY_ADDRESS="local",
    )
    return env


class SkyRLWorker:
    def __init__(self, process, generate):
        self.process = process
        self.generate = generate
        self.pending = {}
        self.next_request = 0
        self.generations = set()
        self.generation_error = None

    async def send(self, message):
        self.process.stdin.write(json.dumps(message, allow_nan=False, separators=(",", ":")).encode() + b"\n")
        await self.process.stdin.drain()

    async def handle_generation(self, message):
        response = dict(kind="generated", call=message["call"])
        try:
            if self.generate is None:
                raise RuntimeError("No generation engine is attached")
            response["result"] = await self.generate(message)
        except Exception as error:
            self.generation_error = error
            response["error"] = repr(error)
        await self.send(response)

    async def read_results(self):
        error = RuntimeError("The SkyRL environment worker closed its pipe")
        try:
            while line := await self.process.stdout.readline():
                message = json.loads(line)
                if message["kind"] == "generate":
                    task = asyncio.create_task(self.handle_generation(message))
                    self.generations.add(task)
                    task.add_done_callback(self.generations.discard)
                    continue
                future = self.pending.pop(message["request"])
                if not future.cancelled():
                    if message["kind"] == "error":
                        future.set_exception(EpisodeError(message["error"]))
                    else:
                        future.set_result((message["payload"], message["seconds"]))
        except Exception as exc:
            error = exc
            raise
        finally:
            for future in self.pending.values():
                if not future.done():
                    future.set_exception(error)

    async def request(self, kind, **values):
        if self.reader.done():
            raise RuntimeError("The SkyRL environment worker stopped")
        self.next_request += 1
        request = self.next_request
        future = asyncio.get_running_loop().create_future()
        self.pending[request] = future
        await self.send(dict(kind=kind, request=request, **values))
        return await future


@asynccontextmanager
async def open_worker(root, model, run_dir, concurrency, generate=None, *, mode="train"):
    root, run_dir = Path(root).resolve(), Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    env = skyrl_environment(root, run_dir)
    env["CUDA_VISIBLE_DEVICES"] = ""
    script = Path(__file__).with_name("skyrl_worker.py").resolve()
    log_path = run_dir / "skyrl-environment.log"
    with log_path.open("ab") as log:
        process = await asyncio.create_subprocess_exec(
            str(root / ".venv/bin/python"), "-P", "-u", str(script), mode, str(model),
            str(run_dir), str(concurrency), cwd=root, env=env, stderr=log,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, limit=16 * 1024**2,
        )
        worker = SkyRLWorker(process, generate)
        try:
            line = await asyncio.wait_for(process.stdout.readline(), 180)
            if not line:
                raise RuntimeError(f"SkyRL environment startup failed. See {log_path}")
            worker.manifest = json.loads(line)
            if worker.manifest["kind"] != "ready":
                raise RuntimeError(f"SkyRL worker handshake failed. See {log_path}")
            worker.reader = asyncio.create_task(worker.read_results())
            yield worker
        finally:
            process.stdin.close()
            try:
                await asyncio.wait_for(process.wait(), 45)
            except asyncio.TimeoutError:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), 10)
                except asyncio.TimeoutError:
                    process.kill()
                    await process.wait()
            if hasattr(worker, "reader"):
                await asyncio.gather(worker.reader, return_exceptions=True)
            if worker.generations:
                await asyncio.gather(*worker.generations, return_exceptions=True)


def episode_token_count(payload):
    return (len(payload["prompt_ids"]) + len(payload["response_ids"])
            + payload.get("final_observation_tokens", 0))


def trajectory_sample(episode, payload, max_length, *, length_penalty_threshold=0,
                      length_penalty_per_token=0.0):
    prompt = payload["prompt_ids"]
    response = payload["response_ids"]
    masks = payload["loss_mask"]
    logprobs = payload["rollout_logprobs"]
    rewards = payload["reward"]
    versions = payload["versions"]
    if logprobs is None or not isinstance(rewards, list):
        raise ValueError("Expected token-level behavior log probabilities and rewards")
    if len(response) != len(masks) or len(logprobs) != len(response) or len(rewards) != len(response):
        raise ValueError("SkyRL response arrays have different lengths")
    positions = [i for i, keep in enumerate(masks) if keep]
    if not positions or len(prompt) + len(response) > max_length:
        return None
    if len(versions) != len(positions):
        raise ValueError("The number of behavior versions differs from the loss mask")
    spans = []
    for i in positions:
        index = len(prompt) + i
        if spans and spans[-1][1] == index:
            spans[-1] = (spans[-1][0], index + 1)
        else:
            spans.append((index, index + 1))
    response_rewards = tuple(rewards[i] for i in positions)
    episode_tokens = episode_token_count(payload)
    if length_penalty_per_token and episode_tokens > length_penalty_threshold:
        prompt_tokens = len(prompt)
        # Each action token owns the positions up to the next action token.
        # This assigns observation costs, including the final observation,
        # to the last token of the action that produced them.
        action_tokens = [prompt_tokens + i for i in positions]
        next_positions = action_tokens[1:] + [episode_tokens]
        response_rewards = tuple(
            reward - length_penalty_per_token * max(0, end - max(start, length_penalty_threshold))
            for reward, start, end in zip(response_rewards, action_tokens, next_positions)
        )
    return RawPPOSample(
        input_ids=tuple(prompt + response),
        response_spans=tuple(spans),
        response_logprobs=tuple(logprobs[i] for i in positions),
        response_rewards=response_rewards,
        boundary_kind="terminated",
        behavior_version=max(versions),
        telemetry_oldest_version=min(versions),
        telemetry_id=str(episode),
    )


async def smoke(root, model, run_dir):
    async with open_worker(root, model, run_dir, 1, mode="smoke") as worker:
        data, seconds = await worker.request("smoke")
        metrics = {}
        for name, payload in data.items():
            sample = trajectory_sample(name, payload, 18432)
            if sample is None:
                raise RuntimeError(f"Smoke case {name} produced no trainable trajectory")
            metrics[name] = {
                "reward": sum(sample.response_rewards),
                "turns": payload["env_metrics"]["turns"],
                "commands": payload["env_metrics"]["environment_interactions"],
                "timed_out": payload["timed_out"], "spans": len(sample.response_spans),
            }
        if ([metrics[name]["reward"] for name in ("positive", "reset", "timeout")] != [1, 0, 0]
                or metrics["positive"]["spans"] < 3 or metrics["positive"]["commands"] != 2
                or not metrics["timeout"]["timed_out"]):
            raise RuntimeError(f"Endless smoke failed: {metrics}")
        return dict(cases=metrics, seconds=seconds, manifest=worker.manifest["hashes"])
