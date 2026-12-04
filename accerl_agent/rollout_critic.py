"""Capture PPO rollout values from the hidden states used for vLLM sampling."""
from __future__ import annotations

import asyncio
import functools
import math

import torch

from accerl_agent.ppo_value import TokenValueHead


VALUE_REQUEST_PREFIX = "accerl_value_"
TokenValue = tuple[float, int]


class RolloutCriticWorker:
    """Installed inside each vLLM GPU worker through its extension class."""

    def __init__(self, runner):
        # vLLM 0.24 can select the V2 runner for MoE models. V1 exposes the
        # input batch directly and calls ``_model_forward``; V2 stores the
        # completed forward in ExecuteModelState until sample_tokens().
        is_v1 = hasattr(runner, "_model_forward") and hasattr(runner, "input_batch")
        is_v2 = hasattr(runner, "execute_model_state") and hasattr(runner, "prepare_inputs")
        if not (is_v1 or is_v2):
            raise RuntimeError(
                "Rollout critic requires a supported vLLM V1 or V2 model runner."
            )
        config = runner.vllm_config
        if (
            config.parallel_config.pipeline_parallel_size != 1
            or config.parallel_config.use_ubatching
            or config.speculative_config is not None
            or not config.model_config.enforce_eager
        ):
            raise ValueError("Rollout critic requires eager execution without PP, DBO or speculation.")
        self.runner = runner
        self.head = None
        self.version = None
        self.records: dict[str, dict[int, TokenValue]] = {}
        if is_v1:
            original = runner._model_forward

            @functools.wraps(original)
            def forward_with_values(*args, **kwargs):
                hidden = original(*args, **kwargs)
                self.capture_v1(hidden)
                return hidden

            runner._model_forward = forward_with_values
        else:
            original = runner.execute_model

            @functools.wraps(original)
            def execute_with_values(*args, **kwargs):
                result = original(*args, **kwargs)
                self.capture_v2()
                return result

            runner.execute_model = execute_with_values

    def load(self, state, version):
        if type(version) is not int or version < 0:
            raise ValueError("Critic snapshot version must be a non-negative optimizer step.")
        tensors = {
            name: torch.tensor(value, dtype=torch.float32, device=self.runner.device)
            for name, value in state.items()
        }
        if not all(torch.isfinite(value).all() for value in tensors.values()):
            raise ValueError("Critic snapshot contains non-finite weights.")
        if self.head is None:
            hidden_size = self.runner.model_config.get_hidden_size()
            self.head = TokenValueHead(hidden_size).to(self.runner.device).eval()
            self.head.requires_grad_(False)
        self.head.load_state_dict(tensors, strict=True)
        self.version = version
        return version

    def capture_v1(self, hidden):
        batch = self.runner.input_batch
        query_start = self.runner.query_start_loc.np
        discard = self.runner.discard_request_mask.np
        positions = []
        for index, request_id in enumerate(batch.req_ids):
            if not request_id.startswith(VALUE_REQUEST_PREFIX) or discard[index]:
                continue
            query_end = int(query_start[index + 1])
            sequence_length = (
                int(batch.num_computed_tokens_cpu[index])
                + query_end - int(query_start[index])
            )
            output_offset = sequence_length - int(batch.num_prompt_tokens[index])
            positions.append((request_id, output_offset, query_end - 1))
        self._capture(hidden, positions)

    @torch.no_grad()
    def capture_v2(self):
        state = self.runner.execute_model_state
        if state is None or state.hidden_states is None:
            return
        input_batch = state.input_batch
        query_start = input_batch.query_start_loc_np
        prompt_lengths = self.runner.req_states.prompt_len.np
        request_rows = []
        requests = []
        for index, request_id in enumerate(input_batch.req_ids):
            if not request_id.startswith(VALUE_REQUEST_PREFIX):
                continue
            max_sequence_length = (
                int(input_batch.num_computed_tokens_np[index])
                + int(query_start[index + 1]) - int(query_start[index])
            )
            prefill_length = int(input_batch.prefill_len_np[index])
            if max_sequence_length < prefill_length:
                continue
            # After preemption, prefill can include already emitted tokens.
            # Offsets are relative to the original prompt for this attempt.
            prompt_length = int(prompt_lengths[input_batch.idx_mapping_np[index]])
            key = request_id.split(":", 1)[0]
            request_rows.append(index)
            requests.append((key, prompt_length, prefill_length))
        if not request_rows:
            return

        hidden = state.hidden_states
        self._validate_capture_state(hidden)
        rows = torch.tensor(request_rows, dtype=torch.long, device=hidden.device)
        # Use the same rows and actual GPU sequence lengths as the sampler.
        # CPU lengths can be optimistic under asynchronous scheduling.
        logits_rows = input_batch.logits_indices.index_select(0, rows)
        values = self.head(hidden.index_select(0, logits_rows)).float()
        lengths = input_batch.seq_lens.index_select(0, rows).double()
        captured = torch.stack((lengths, values), dim=1).cpu().tolist()
        for (key, prompt_length, prefill_length), (length, value) in zip(
            requests, captured, strict=True,
        ):
            if length >= prefill_length:
                output_offset = int(length) - prompt_length
                record = self.records.setdefault(key, {})
                record.setdefault(output_offset, (value, self.version))

    def _validate_capture_state(self, hidden) -> None:
        if (
            self.head is None or self.version is None
            or not isinstance(hidden, torch.Tensor) or hidden.ndim != 2
        ):
            raise RuntimeError("Rollout critic did not receive initialized token hidden states.")

    @torch.no_grad()
    def _capture(self, hidden, positions: list[tuple[str, int, int]]) -> None:
        if not positions:
            return
        self._validate_capture_state(hidden)
        rows = []
        destinations = []
        for request_id, output_offset, hidden_row in positions:
            if output_offset < 0 or not 0 <= hidden_row < hidden.shape[0]:
                raise RuntimeError("Rollout value position is outside the sampling batch.")
            # vLLM appends a random suffix to external IDs; ':' is our delimiter.
            key = request_id.split(":", 1)[0]
            record = self.records.setdefault(key, {})
            # Keep the first value if vLLM recomputes an already sampled position.
            if output_offset not in record:
                destinations.append((record, output_offset))
                rows.append(hidden_row)
        if rows:
            values = self.head(hidden[rows]).float().cpu().tolist()
            for (record, output_offset), value in zip(destinations, values, strict=True):
                record[output_offset] = (value, self.version)

    def take(self, keys: list[str]) -> dict[str, dict[int, TokenValue]]:
        return {key: self.records.pop(key) for key in keys if key in self.records}


class RolloutCriticWorkerExtension:
    """Named RPCs keep the engine's default safe serialization enabled."""

    def load_rollout_critic(self, state, version):
        if not hasattr(self, "_accerl_rollout_critic"):
            self._accerl_rollout_critic = RolloutCriticWorker(self.model_runner)
        return self._accerl_rollout_critic.load(state, version)

    def take_rollout_values(self, keys):
        return self._accerl_rollout_critic.take(keys)


async def all_worker_rpc(engine, method, **kwargs):
    # vLLM's DP frontend broadcasts collective_rpc but returns only engine 0's
    # result. Read every engine explicitly so trajectories routed to other DP
    # replicas are not lost. This adapter uses the pinned vLLM client API.
    client = engine.engine_core
    engines = getattr(client, "core_engines", ())
    if len(engines) > 1:
        groups = await asyncio.gather(*[
            client._call_utility_async(
                "collective_rpc", method, None, (), kwargs, engine=core
            )
            for core in engines
        ])
        return [item for group in groups for item in group]
    return await engine.collective_rpc(method, kwargs=kwargs)


class RolloutCriticClient:
    """Fetch and release recorded values in batches as generation attempts end."""

    def __init__(self, engine):
        self.engine = engine
        self._pending: list[
            tuple[str, int, asyncio.Future[tuple[list[float], list[int]]]]
        ] = []
        self._collector: asyncio.Task[None] | None = None

    async def load(self, state, version):
        versions = await all_worker_rpc(
            self.engine, "load_rollout_critic", state=state, version=version
        )
        if not versions or any(item != version for item in versions):
            raise RuntimeError("vLLM workers did not acknowledge the same critic snapshot.")

    async def take(self, request_id: str, token_count: int) -> tuple[list[float], list[int]]:
        if not request_id.startswith(VALUE_REQUEST_PREFIX) or not request_id.endswith(":"):
            raise ValueError("Rollout values require a tracked generation request ID.")
        if token_count < 0:
            raise ValueError("Rollout value token count cannot be negative.")
        future = asyncio.get_running_loop().create_future()
        self._pending.append((request_id[:-1], token_count, future))
        if self._collector is None:
            self._collector = asyncio.create_task(self._collect())
        return await future

    async def _collect(self) -> None:
        pending = []
        try:
            while self._pending:
                pending, self._pending = self._pending, []
                keys = list(dict.fromkeys(key for key, _, _ in pending))
                try:
                    # Consume records even when the frontend waiter was canceled.
                    workers = await all_worker_rpc(self.engine, "take_rollout_values", keys=keys)
                except Exception as exc:
                    for _, _, future in pending:
                        if not future.done():
                            future.set_exception(exc)
                    continue
                for key, token_count, future in pending:
                    if future.done():
                        continue
                    try:
                        future.set_result(self._align_values(workers, key, token_count))
                    except Exception as exc:
                        future.set_exception(exc)
        except asyncio.CancelledError:
            for _, _, future in (*pending, *self._pending):
                future.cancel()
            self._pending.clear()
            raise
        finally:
            self._collector = None

    @staticmethod
    def _align_values(workers, key: str, token_count: int) -> tuple[list[float], list[int]]:
        if token_count == 0:
            return [], []
        records = [worker[key] for worker in workers if key in worker]
        if not records:
            raise RuntimeError(f"No vLLM worker returned rollout values for {key}.")
        values, versions = [], []
        for offset in range(token_count):
            entry = records[0].get(offset)
            if entry is None:
                raise RuntimeError(f"Missing rollout value for {key} at output offset {offset}.")
            if any(record.get(offset) != entry for record in records[1:]):
                raise RuntimeError(f"vLLM worker ranks disagree on rollout values for {key}.")
            value, version = entry
            if not math.isfinite(value) or type(version) is not int or version < 0:
                raise RuntimeError(f"Invalid value or snapshot version for {key} at offset {offset}.")
            values.append(value)
            versions.append(version)
        return values, versions
