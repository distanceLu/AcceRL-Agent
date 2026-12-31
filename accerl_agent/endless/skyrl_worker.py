"""CPU worker launched inside the existing SkyRL environment."""

import asyncio
from contextvars import ContextVar
import json
from pathlib import Path
import sys
import time


async def serve(mode, model, run_dir, concurrency):
    # Keep the private JSON channel clean when a native dependency logs.
    wire = sys.stdout
    sys.stdout = sys.stderr
    import pyarrow.parquet as pq
    from skyrl_gym.envs import register
    from skyrl_train.evaluate import evaluate
    from skyrl_train.generators.skyrl_gym_generator import SkyRLGymGenerator
    from transformers import AutoTokenizer

    from run import ROOT, load_config, validate_split
    from terminal_env import EndlessEnvironment

    from argparse import Namespace
    from dataclasses import asdict

    split = json.loads((ROOT / "data/split.json").read_text())
    validate_split(split)
    namespace = Namespace(
        model=Path(model), run_dir=Path(run_dir), checkpoint=None, mode="train", pause_at=None,
    )
    cfg = load_config(namespace, split)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    rows = {}
    for name in ("train", "validation"):
        entries = pq.read_table(ROOT / "data" / f"{name}.parquet").to_pylist()
        if [entry["task_id"] for entry in entries] != split[name]:
            raise ValueError(f"{name} task order differs from the frozen split")
        for row in entries:
            task_dir = str((ROOT / "tasks" / row["task_id"]).resolve())
            if row["extra_info"]["task_dir"] != task_dir or row["extra_info"]["max_time"] != 300:
                raise ValueError("Frozen task metadata does not match the prepared environment")
            rows[row["task_id"]] = row

    current = ContextVar("current_endless_episode")
    limits = asyncio.Semaphore(concurrency)
    pending_calls = {}
    next_call = 0

    def send(data):
        wire.write(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
        wire.flush()

    class Environment(EndlessEnvironment):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            current.get()["env"] = self
            self.outcome = {}

        def step(self, action):
            result = super().step(action)
            self.outcome = result["metadata"]
            return result

    register(id="endless", entry_point=Environment)

    class Client:
        async def generate(self, request):
            nonlocal next_call
            context = current.get()
            ids, = request["prompt_token_ids"]
            options = request.get("sampling_params") or {}
            prompt_budget = cfg.generator.max_input_length
            gen_budget = options.get("max_tokens", cfg.generator.sampling_params.max_generate_length)
            if len(ids) > prompt_budget or gen_budget != 2048:
                raise ValueError("Request exceeds the frozen SkyRL turn protocol")
            actions = context.get("actions")
            if actions is not None:
                tokens = tokenizer.encode(next(actions), add_special_tokens=False) + [tokenizer.eos_token_id]
                result = {"tokens": tokens, "logprobs": [-0.1] * len(tokens),
                          "versions": [0] * len(tokens), "stop_reason": "stop"}
            else:
                next_call += 1
                call = next_call
                future = asyncio.get_running_loop().create_future()
                pending_calls[call] = future
                try:
                    send(dict(kind="generate", call=call, ids=ids, max_tokens=gen_budget,
                              episode=context.get("episode"), turn=len(context["versions"])))
                    result = await future
                finally:
                    pending_calls.pop(call, None)
            tokens = result["tokens"]
            context["versions"].append(result["versions"])
            context["sampled_tokens"] += len(tokens)
            context["inference_seconds"] += result.get("seconds", 0.0)
            context["sync_wait_seconds"] += result.get("sync_wait_seconds", 0.0)
            context["kv_cache_recompute_seconds"] += result.get("kv_cache_recompute_seconds", 0.0)
            context["kv_cache_recompute_count"] += result.get("kv_cache_recompute_count", 0)
            if result["stop_reason"] == "abort":
                raise RuntimeError("Inference aborted before the turn completed")
            if not tokens:
                raise RuntimeError("vLLM produced no tokens")
            return dict(responses=[tokenizer.decode(
                tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False,
            )], response_ids=[tokens], stop_reasons=[result["stop_reason"]],
                response_logprobs=[result["logprobs"]])

    class Generator(SkyRLGymGenerator):
        def get_obs_ids_from_obs(self, new_obs, is_done):
            obs_ids = super().get_obs_ids_from_obs(new_obs, is_done)
            # SkyRL trims the final observation from the training transcript.
            current.get()["final_observation_tokens"] = len(obs_ids)
            return obs_ids

        async def agent_loop(self, *args, **kwargs):
            supplied = current.get(None)
            context = supplied if supplied is not None else self.new_context()
            async with limits:
                token = current.set(context)
                try:
                    return await super().agent_loop(*args, **kwargs)
                finally:
                    try:
                        env = context.get("env")
                        if env is not None and env.env.instance_name:
                            await self._run_in_executor_if_available(env.close)
                    finally:
                        current.reset(token)

        @staticmethod
        def new_context(**kwargs):
            return dict(versions=[], sampled_tokens=0, inference_seconds=0.0, sync_wait_seconds=0.0,
                        kv_cache_recompute_seconds=0.0, kv_cache_recompute_count=0,
                        final_observation_tokens=0, **kwargs)

    generator = Generator(cfg.generator, cfg.environment.skyrl_gym, Client(), tokenizer, model)

    async def episode(task_id, context, overrides=None):
        row = rows[task_id]
        extras = dict(row, extra_info=dict(row["extra_info"], **(overrides or {})))
        token = current.set(context)
        try:
            out = await generator.agent_loop(
                row["prompt"], "endless", extras,
                cfg.generator.sampling_params.max_generate_length, cfg.generator.max_input_length,
            )
        finally:
            current.reset(token)
        result = asdict(out)
        result["versions"] = [version for turn in context["versions"] for version in turn]
        result["sampled_tokens"] = context["sampled_tokens"]
        result["inference_seconds"] = context["inference_seconds"]
        result["sync_wait_seconds"] = context["sync_wait_seconds"]
        result["kv_cache_recompute_seconds"] = context["kv_cache_recompute_seconds"]
        result["kv_cache_recompute_count"] = context["kv_cache_recompute_count"]
        result["final_observation_tokens"] = context["final_observation_tokens"]
        outcome = context["env"].outcome
        result["timed_out"] = bool(outcome.get("timed_out", False))
        result["failed_init"] = bool(outcome.get("init_failed", False))
        return result

    async def dispatch(message):
        request = message["request"]
        started = time.monotonic()
        try:
            kind = message["kind"]
            if kind == "episode":
                if message["task_id"] not in train_ids:
                    raise ValueError("Training accepts only frozen training IDs")
                payload = await episode(
                    message["task_id"], generator.new_context(episode=message["episode"]),
                )
            elif kind == "eval":
                import torch
                from skyrl_train.dataset import PromptDataset
                from torchdata.stateful_dataloader import StatefulDataLoader

                cfg.trainer.export_path = str(Path(run_dir) / "validation")
                # Keep validation in this process. The environment worker already
                # has active Torch and executor threads when evaluation starts.
                dataset = PromptDataset(
                    datasets=cfg.data.val_data,
                    tokenizer=tokenizer,
                    max_prompt_length=cfg.trainer.max_prompt_length,
                    num_workers=None,
                )
                if len(dataset) != len(split["validation"]):
                    raise RuntimeError("SkyRL filtered frozen validation rows")
                dataloader = StatefulDataLoader(
                    dataset,
                    batch_size=cfg.trainer.eval_batch_size,
                    shuffle=False,
                    collate_fn=dataset.collate_fn,
                    num_workers=0,
                    drop_last=False,
                    generator=torch.Generator().manual_seed(cfg.trainer.seed),
                )
                payload = await evaluate(dataloader, generator, cfg, message["step"], tokenizer)
                payload = {key: float(value) for key, value in payload.items()}
            elif kind == "smoke" and mode == "smoke":
                from container_smoke import DONE, KNOWN_TASK
                positive = [
                    "<command>iconv -f ISO-8859-1 -t UTF-8 /home/user/configs/legacy.conf >/home/user/configs/legacy.conf.utf8</command>",
                    """<command>printf '%s | %s | %s | ISO-8859-1 | UTF-8 | OK\n' "$(date -u '+%Y-%m-%d %H:%M:%S')" /home/user/configs/legacy.conf /home/user/configs/legacy.conf.utf8 > /home/user/change_logs/encoding_migration.log</command>""",
                    DONE,
                ]
                payload = {
                    "positive": await episode(KNOWN_TASK, generator.new_context(actions=iter(positive))),
                    "reset": await episode(KNOWN_TASK, generator.new_context(actions=iter([DONE]))),
                    "timeout": await episode(
                        KNOWN_TASK, generator.new_context(actions=iter([DONE])), dict(max_time=0),
                    ),
                }
            else:
                raise ValueError(f"Unknown worker operation: {kind}")
            send(dict(kind="result", request=request, payload=payload, seconds=time.monotonic() - started))
        except Exception as exc:
            import traceback

            traceback.print_exc()
            send(dict(kind="error", request=request, error=f"{type(exc).__name__}: {exc}"))

    train_ids = frozenset(split["train"])
    from prepare import sha256

    protocol = {
        "model_revision": Path(model).name,
        "max_turns": cfg.generator.max_turns,
        "max_input_length": cfg.generator.max_input_length,
        "train_sampling": dict(cfg.generator.sampling_params),
        "eval_sampling": dict(cfg.generator.eval_sampling_params),
        "container_runner_sha256": sha256(ROOT / "baseline/terminal_env.py"),
        "generator_sha256": sha256(ROOT / "SkyRL/skyrl-train/skyrl_train/generators/skyrl_gym_generator.py"),
    }
    send(dict(kind="ready", train=split["train"], validation=split["validation"],
              hashes=split["parquet_sha256"], protocol=protocol))
    tasks = set()
    while line := await asyncio.to_thread(sys.stdin.buffer.readline):
        message = json.loads(line)
        if message["kind"] == "generated":
            future = pending_calls[message["call"]]
            if "error" in message:
                future.set_exception(RuntimeError(message["error"]))
            else:
                future.set_result(message["result"])
        else:
            task = asyncio.create_task(dispatch(message))
            tasks.add(task)
            task.add_done_callback(tasks.discard)
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    if generator.env_executor:
        generator.env_executor.shutdown()


if __name__ == "__main__":
    asyncio.run(serve(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])))
