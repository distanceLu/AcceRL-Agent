from __future__ import annotations

import argparse
import asyncio
import glob
import inspect
import json
import math
import os
import random
import shlex
import socket
import sys
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field, fields as dataclass_fields, replace
from typing import Any, Dict, Iterable, List, Literal, Tuple

# Keep direct script execution import-compatible, then delegate to the
# canonical package module in the __main__ block below.
if __package__ in (None, ""):
    package_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if package_root not in sys.path:
        sys.path.insert(0, package_root)

import ray
import textworld
import textworld.gym
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

import vllm
from vllm import SamplingParams
from vllm.config import WeightTransferConfig
from vllm.distributed.weight_transfer.base import (
    WeightTransferInitRequest,
    WeightTransferUpdateRequest,
)
from vllm.distributed.weight_transfer.nccl_engine import (
    NCCLTrainerSendWeightsArgs,
    NCCLWeightTransferEngine,
    NCCLWeightTransferInitInfo,
    NCCLWeightTransferUpdateInfo,
)
from vllm.v1.executor import Executor

from accerl_agent.ppo_value import (
    HLGaussValueHead,
    TokenValueHead,
    load_value_head_checkpoint,
    save_value_head_checkpoint,
)
from accerl_agent.moe_ep import (
    ExpertParallelSetup,
    estimate_ep_dispatch_temporary_bytes,
    install_qwen2_moe_expert_parallel,
    materialize_missing_expert_grads,
    validate_expert_parallel_setup,
)
from accerl_agent.rl_data import (
    GRPOSample,
    RLSample,
    RawPPOSample,
    TerminationReason,
    _compute_batched_token_gae_unchecked,
    _parallel_reverse_affine_scan,
    classify_textworld_termination_reason,
    freeze_rollout_ppo_response_targets,
    textworld_ppo_boundary_is_terminal,
)
from accerl_agent.rollout_critic import VALUE_REQUEST_PREFIX, RolloutCriticClient
from accerl_agent.varlen_batching import pack_sequence_indices, split_packs_to_count
from accerl_agent.ppo_early_stop import (
    K2EarlyStopState, K2TokenFilterState, RawTokenKLState, graph_zero,
)
from accerl_agent.textworld_game_scheduler import ShuffledGameQueue
from accerl_agent.textworld_pbrs import TextWorldPotential, token_pbrs_reward
from accerl_agent.textworld_reward_stats import (
    ACTION_REWARD_METRICS_PREFIX,
    ActionRewardStats,
    summarize_action_rewards,
)
from accerl_agent.sharded_adamw import ShardAdamW, local_shard, plan_moment_offload


def get_local_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def find_open_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def wait_for_selected_ray_actor_debugger(role: str, rank: int) -> None:
    """Wait for debugpy in the Ray actor selected through the environment."""
    selected_role_value = os.environ.get("ACCERL_DEBUG_ROLE", "").strip().lower()
    if not selected_role_value:
        return

    valid_roles = {"trainer", "infer", "rollout", "replay"}
    if selected_role_value == "all":
        selected_roles = valid_roles
    else:
        selected_roles = {
            "replay" if item.strip() == "replaybuffer" else item.strip()
            for item in selected_role_value.split(",")
            if item.strip()
        }
    invalid_roles = selected_roles - valid_roles
    if not selected_roles or invalid_roles:
        raise ValueError(
            "ACCERL_DEBUG_ROLE must be trainer, infer, rollout, replay "
            "(or replaybuffer), all, or a comma-separated combination; "
            f"got {selected_role_value!r}"
        )
    if role not in selected_roles:
        return

    if role == "infer":
        selected_rank = 0
    else:
        debug_rank_value = os.environ.get("ACCERL_DEBUG_RANK", "0")
        try:
            selected_rank = int(debug_rank_value)
        except ValueError as exc:
            raise ValueError(
                "ACCERL_DEBUG_RANK must be an integer, "
                f"got {debug_rank_value!r}"
            ) from exc
    if rank != selected_rank:
        return

    try:
        import debugpy
    except ImportError as exc:
        raise RuntimeError(
            "ACCERL_DEBUG_ROLE is set, but debugpy is not installed in the "
            "Ray actor environment."
        ) from exc

    debug_host = os.environ.get("ACCERL_DEBUG_HOST", "127.0.0.1")
    default_ports = {
        "trainer": 5678,
        "infer": 5679,
        "rollout": 5680,
        "replay": 5681,
    }
    role_port_variable = f"ACCERL_DEBUG_{role.upper()}_PORT"
    debug_port_value = os.environ.get(
        role_port_variable,
        os.environ.get("ACCERL_DEBUG_PORT", str(default_ports[role])),
    )
    try:
        debug_port = int(debug_port_value)
    except ValueError as exc:
        raise ValueError(
            f"{role_port_variable} must be an integer, "
            f"got {debug_port_value!r}"
        ) from exc

    debugpy.listen((debug_host, debug_port))
    print(
        f"[debug] {role} rank {rank} waiting for debugger at "
        f"{debug_host}:{debug_port}...",
        flush=True,
    )
    debugpy.wait_for_client()
    print(f"[debug] {role} rank {rank} debugger attached.", flush=True)


@dataclass(frozen=True)
class PreparedVarlenPack:
    """One CPU-resident pack prepared for a Varlen optimizer window."""

    batch: Dict[str, torch.Tensor]
    total_token_count: int
    valid_token_count: int
    max_seqlen: int
    version_lag_sum: float
    sample_count: int
    valid_trajectory_count: int = 0
    telemetry_samples: tuple = ()


@dataclass(frozen=True)
class PPOValueView:
    """Response-aligned critic predictions and boundaries used by GAE."""

    current_values: torch.Tensor
    rewards: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    response_sample_indices: torch.Tensor
    response_ordinals: torch.Tensor
    response_counts: torch.Tensor
    bootstrap_values: torch.Tensor
    bootstrap_mask: torch.Tensor
    action_end_mask: torch.Tensor | None = field(default=None, kw_only=True)
    value_logits: torch.Tensor | None = field(default=None, kw_only=True)


@dataclass(frozen=True)
class PPOFlatTokenView(PPOValueView):
    """Layout-independent token tensors consumed by the PPO objective."""

    current_logprobs: torch.Tensor
    old_logprobs: torch.Tensor
    model_outputs_finite: torch.Tensor | None = None
    policy_entropy: torch.Tensor | None = None


@dataclass(frozen=True)
class FrozenPPOTargets:
    """CPU-resident PPO targets frozen at optimizer-window start."""

    raw_advantages: torch.Tensor
    returns: torch.Tensor
    cpu_rng_state: torch.Tensor
    cuda_rng_state: torch.Tensor | None


class PackedTensorStats:
    """Named scalar statistics packed into one tensor for one all-reduce."""

    @classmethod
    def names(cls) -> Tuple[str, ...]:
        return tuple(item.name for item in dataclass_fields(cls))

    @classmethod
    def zeros(cls, device) -> torch.Tensor:
        return torch.zeros(
            len(dataclass_fields(cls)),
            device=device,
            dtype=torch.float64,
        )

    def pack(self) -> torch.Tensor:
        values = [
            getattr(self, item.name)
            for item in dataclass_fields(self)
        ]
        if any(
            not isinstance(value, torch.Tensor) or value.ndim != 0
            for value in values
        ):
            raise TypeError("Packed statistics fields must be scalar tensors.")
        return torch.stack(values).detach().to(dtype=torch.float64)

    @classmethod
    def unpack(cls, packed: torch.Tensor):
        expected_shape = (len(dataclass_fields(cls)),)
        if packed.shape != expected_shape:
            raise ValueError(
                f"{cls.__name__} expected packed shape {expected_shape}, "
                f"got {tuple(packed.shape)}."
            )
        return cls(**{
            item.name: packed[index]
            for index, item in enumerate(dataclass_fields(cls))
        })

    def to_float_dict(self) -> Dict[str, float]:
        values = self.pack().tolist()
        return {
            item.name: float(values[index])
            for index, item in enumerate(dataclass_fields(self))
        }


@dataclass(frozen=True)
class GRPOReductionStats(PackedTensorStats):
    policy_trajectory_sum: torch.Tensor
    old_new_kl_k3_trajectory_sum: torch.Tensor
    old_new_kl_k3_token_sum: torch.Tensor
    ppo_clip_count: torch.Tensor
    valid_trajectory_count: torch.Tensor


@dataclass(frozen=True)
class PPOReductionStats(PackedTensorStats):
    policy_trajectory_sum: torch.Tensor
    value_loss_trajectory_sum: torch.Tensor
    kl_trajectory_sum: torch.Tensor
    value_loss_token_sum: torch.Tensor
    value_squared_error_sum: torch.Tensor
    hl_gauss_entropy_sum: torch.Tensor
    hl_gauss_clipped_count: torch.Tensor
    kl_token_sum: torch.Tensor
    valid_trajectory_count: torch.Tensor
    clip_count: torch.Tensor
    value_sum: torch.Tensor
    return_sum: torch.Tensor
    return_sq_sum: torch.Tensor
    raw_advantage_sum: torch.Tensor
    raw_advantage_sq_sum: torch.Tensor
    raw_advantage_count: torch.Tensor
    terminated_count: torch.Tensor
    truncated_count: torch.Tensor
    policy_entropy_sum: torch.Tensor
    policy_entropy_token_count: torch.Tensor


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _raise_if_nonfinite_tensors(
    named_tensors: Iterable[Tuple[str, torch.Tensor]],
    *,
    context: str,
    synchronize: bool = True,
) -> None:
    """Fail every trainer rank when any supplied tensor is non-finite."""
    tensors = list(named_tensors)
    if not tensors:
        raise ValueError("named_tensors must be non-empty")
    if not context:
        raise ValueError("context must be non-empty")

    local_tensors = []
    for name, tensor in tensors:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Finite-check field {name!r} must be a tensor.")
        to_local = getattr(tensor, "to_local", None)
        local_tensor = to_local() if callable(to_local) else tensor
        local_tensors.append((str(name), local_tensor))

    check_device = local_tensors[0][1].device
    if any(tensor.device != check_device for _, tensor in local_tensors):
        raise ValueError("Finite-check tensors must be on the same device.")
    field_checks = []
    for _, tensor in local_tensors:
        if tensor.numel() == 0:
            field_checks.append(
                torch.ones((), device=check_device, dtype=torch.bool)
            )
            continue
        # Checking only the reduction bounds avoids materializing a boolean
        # tensor as large as the selected-logits matrix. amin/amax propagate
        # NaN and preserve +/-Inf, so both bounds must be finite.
        bounds = torch.stack((tensor.amin(), tensor.amax()))
        field_checks.append(torch.isfinite(bounds).all())
    local_all_finite = torch.stack(field_checks).all()
    any_nonfinite = (~local_all_finite).to(dtype=torch.int32)
    if synchronize and dist.is_available() and dist.is_initialized():
        dist.all_reduce(any_nonfinite, op=dist.ReduceOp.MAX)
    if int(any_nonfinite.item()) == 0:
        return

    local_nonfinite_names = [
        name
        for (name, _), field_is_finite in zip(local_tensors, field_checks)
        if not bool(field_is_finite.item())
    ]
    location = (
        f"local fields={local_nonfinite_names[:8]}"
        if local_nonfinite_names
        else "a different distributed rank"
    )
    raise RuntimeError(
        f"Non-finite tensor detected during {context}: {location}."
    )


def _compute_token_logprobs_fp32(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Compute token logprobs before BF16 output quantization can occur."""
    return -F.cross_entropy(
        logits.float(),
        labels,
        reduction="none",
    )


@torch.no_grad()
def _compute_policy_entropy_sum(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Sum full-vocabulary entropy in nats over the selected action positions."""
    entropy_sum = logits.new_zeros((), dtype=torch.float32)
    for chunk in logits.split(64):
        log_probs = F.log_softmax(chunk.float() / temperature, dim=-1)
        entropy_sum -= log_probs.exp().mul_(log_probs).sum()
    return entropy_sum


def pick_dtype(dtype_name: str) -> torch.dtype:
    """Resolve the only supported training compute dtype."""
    if dtype_name != "bfloat16":
        raise ValueError(
            "TextWorld training only supports bfloat16; got "
            f"{dtype_name!r}."
        )
    return torch.bfloat16


def torch_dtype_name(dtype: torch.dtype) -> str:
    """Return the canonical wire/config name for a supported torch dtype."""
    names = {
        torch.bfloat16: "bfloat16",
        torch.float32: "float32",
    }
    try:
        return names[dtype]
    except KeyError as exc:
        raise ValueError(f"Unsupported training dtype: {dtype}") from exc


def build_policy_mixed_precision_policy(
    compute_dtype: torch.dtype,
) -> MixedPrecisionPolicy:
    """Keep FSDP2 shards in FP32 while computing exclusively in BF16."""
    if compute_dtype is not torch.bfloat16:
        raise ValueError(
            "FSDP policy compute dtype must be bfloat16; got "
            f"{compute_dtype}."
        )
    return MixedPrecisionPolicy(
        param_dtype=compute_dtype,
        reduce_dtype=torch.float32,
    )


def estimate_fsdp_static_memory_bytes(
    *,
    total_parameter_numel: int,
    largest_fsdp_group_numel: int,
    largest_fp32_group_numel: int = 0,
    world_size: int,
    compute_dtype: torch.dtype,
    dispatcher_temporary_bytes: int = 0,
    retained_compute_bytes: int = 0,
) -> Dict[str, int]:
    """Estimate the per-rank static/optimizer peak for full-policy AdamW."""
    if total_parameter_numel < 1:
        raise ValueError("total_parameter_numel must be positive.")
    if largest_fsdp_group_numel < 1:
        raise ValueError("largest_fsdp_group_numel must be positive.")
    if largest_fsdp_group_numel > total_parameter_numel:
        raise ValueError(
            "largest_fsdp_group_numel cannot exceed total_parameter_numel."
        )
    if not 0 <= largest_fp32_group_numel <= total_parameter_numel:
        raise ValueError(
            "largest_fp32_group_numel must be between zero and "
            "total_parameter_numel."
        )
    if world_size < 1:
        raise ValueError("world_size must be positive.")
    if compute_dtype is not torch.bfloat16:
        raise ValueError("compute_dtype must be bfloat16.")
    if dispatcher_temporary_bytes < 0:
        raise ValueError("dispatcher_temporary_bytes must be non-negative.")
    if retained_compute_bytes < 0:
        raise ValueError("retained_compute_bytes must be non-negative.")

    fp32_shard_bytes = math.ceil(
        total_parameter_numel * torch.float32.itemsize / world_size
    )
    persistent_bytes = fp32_shard_bytes * 4
    optimizer_temporary_bytes = fp32_shard_bytes
    largest_compute_group_bytes = max(
        largest_fsdp_group_numel * compute_dtype.itemsize,
        largest_fp32_group_numel * torch.float32.itemsize,
    )
    total_bytes = (
        persistent_bytes
        + optimizer_temporary_bytes
        + largest_compute_group_bytes
        + dispatcher_temporary_bytes
        + retained_compute_bytes
    )
    estimate = {
        "fp32_parameter_gradient_moment_bytes": persistent_bytes,
        "optimizer_temporary_bytes": optimizer_temporary_bytes,
        "largest_compute_group_bytes": largest_compute_group_bytes,
        "total_bytes": total_bytes,
    }
    if dispatcher_temporary_bytes:
        estimate["dispatcher_temporary_bytes"] = dispatcher_temporary_bytes
    if retained_compute_bytes:
        estimate["retained_compute_bytes"] = retained_compute_bytes
    return estimate


def get_fsdp_static_memory_limit_bytes(
    free_device_bytes: int,
    fraction_limit: float,
) -> int:
    """Convert a free-memory fraction into a deterministic byte limit."""
    if free_device_bytes < 1:
        raise ValueError("free_device_bytes must be positive.")
    if not 0.0 < fraction_limit <= 1.0:
        raise ValueError("fraction_limit must be in (0, 1].")
    return int(free_device_bytes * fraction_limit)


def prepare_weight_for_transfer(
    tensor: torch.Tensor,
    transfer_dtype: torch.dtype,
) -> torch.Tensor:
    """Detach and cast one full policy tensor for the vLLM payload."""
    if transfer_dtype is not torch.bfloat16:
        raise ValueError("vLLM transfer dtype must be bfloat16.")
    return tensor.detach().to(dtype=transfer_dtype)


# 每个 trajectory 的 token 先平均，之后再对所有 trajectory 求和，确保每条 trajectory 对 loss 等权
def sum_token_values_by_trajectory(
    token_values: torch.Tensor,
    token_sample_indices: torch.Tensor,
    sample_count: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return trajectory-mean sum, token sum, and valid trajectory count.

    Importance ratios remain token-level. This reducer only changes how the
    resulting PPO/GRPO token objectives contribute to optimization: every
    trajectory with at least one valid response token contributes one
    within-trajectory token mean.
    """
    if token_values.ndim != 1 or token_sample_indices.ndim != 1:
        raise ValueError("RL token values and sample indices must be 1-D.")
    if token_values.numel() != token_sample_indices.numel():
        raise ValueError(
            "RL token values and sample indices must have equal lengths."
        )
    if sample_count < 0:
        raise ValueError("RL sample count must be non-negative.")
    if token_sample_indices.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise TypeError("RL sample indices must use an integer dtype.")
    if token_sample_indices.device != token_values.device:
        raise ValueError(
            "RL token values and sample indices must share a device."
        )
    
    response_counts = torch.bincount(
        token_sample_indices.long(),
        minlength=sample_count,
    )
    trajectory_sums = token_values.new_zeros(sample_count)
    trajectory_sums.scatter_add_(
        0,
        token_sample_indices.long(),
        token_values,
    )
    valid_trajectory_mask = response_counts > 0
    trajectory_mean_sum = (
        trajectory_sums
        / response_counts.clamp_min(1).to(dtype=token_values.dtype)
    )[valid_trajectory_mask].sum()
    return (
        trajectory_mean_sum,
        token_values.sum(),
        valid_trajectory_mask.sum(),
    )


def make_grpo_varlen_batch(
    examples: List[GRPOSample],
) -> Dict[str, torch.Tensor]:
    """Pack compact GRPO response spans into a response-only loss layout."""
    if not examples:
        raise ValueError("At least one example is required for varlen packing.")
    if not all(isinstance(example, GRPOSample) for example in examples):
        raise TypeError("GRPO varlen packing only accepts GRPOSample inputs.")

    input_ids = []
    response_logprobs = []
    position_ids = []
    cu_seqlens = [0]
    target_indices = []
    response_sample_indices = []

    for sequence_id, example in enumerate(examples):
        length = len(example.input_ids)
        sequence_start = cu_seqlens[-1]
        input_ids.extend(example.input_ids)
        position_ids.extend(range(length))
        cu_seqlens.append(sequence_start + length)
        local_targets = [
            position
            for start, end in example.response_spans
            for position in range(start, end)
        ]
        target_indices.extend(
            sequence_start + position for position in local_targets
        )
        response_logprobs.extend(example.response_logprobs)
        response_sample_indices.extend([sequence_id] * len(local_targets))

    return {
        "input_ids": torch.tensor([input_ids], dtype=torch.long),
        "position_ids": torch.tensor([position_ids], dtype=torch.long),
        "cu_seqlens": torch.tensor(cu_seqlens, dtype=torch.int32),
        "response_logprobs": torch.tensor(
            response_logprobs,
            dtype=torch.float32,
        ),
        "sample_advantages": torch.tensor(
            [example.advantage for example in examples], dtype=torch.float32
        ),
        "response_sample_indices": torch.tensor(
            response_sample_indices,
            dtype=torch.long,
        ),
        "target_indices": torch.tensor(target_indices, dtype=torch.long),
    }


def _make_ppo_varlen_batch_unchecked(
    examples: List[RawPPOSample],
    *,
    action_discount: bool = False,
) -> Dict[str, torch.Tensor]:
    """Pack immutable, constructor-validated PPO replay samples."""

    input_ids: List[int] = []
    response_logprobs: List[float] = []
    response_rewards: List[float] = []
    response_terminated: List[bool] = []
    response_truncated: List[bool] = []
    response_action_ends: List[bool] = []
    position_ids: List[int] = []
    cu_seqlens = [0]
    target_indices: List[int] = []
    response_sample_indices: List[int] = []
    response_ordinals: List[int] = []
    response_counts: List[int] = []
    bootstrap_sample_indices: List[int] = []
    bootstrap_prediction_indices: List[int] = []

    for sequence_id, example in enumerate(examples):
        length = len(example.input_ids)
        sequence_start = cu_seqlens[-1]
        input_ids.extend(example.input_ids)
        position_ids.extend(range(length))
        cu_seqlens.append(sequence_start + length)

        local_targets = [
            position
            for start, end in example.response_spans
            for position in range(start, end)
        ]
        if action_discount:
            for start, end in example.response_spans:
                response_action_ends.extend([False] * (end - start - 1))
                response_action_ends.append(True)
        response_count = len(local_targets)
        target_indices.extend(
            sequence_start + position for position in local_targets
        )
        response_logprobs.extend(example.response_logprobs)
        response_rewards.extend(example.response_rewards)
        response_sample_indices.extend([sequence_id] * response_count)
        response_ordinals.extend(range(response_count))
        response_counts.append(response_count)
        response_terminated.extend([False] * response_count)
        response_truncated.extend([False] * response_count)
        if example.boundary_kind == "terminated":
            response_terminated[-1] = True
        else:
            response_truncated[-1] = True
            packed_bootstrap = sequence_start + length - 1
            bootstrap_sample_indices.append(sequence_id)
            bootstrap_prediction_indices.append(packed_bootstrap)

    prediction_indices = [index - 1 for index in target_indices]

    # 找出模型需要计算的位置
    selected_positions = sorted(
        set(prediction_indices + bootstrap_prediction_indices)
    )
    # 建立原始位置到精简列号的映射
    selected_column_by_position = {
        position: column for column, position in enumerate(selected_positions)
    }
    # 找到 response logits 对应的精简列
    response_selected_columns = [
        selected_column_by_position[position] for position in prediction_indices
    ]
    # 找到 bootstrap hidden 对应的精简列
    bootstrap_selected_columns = [
        selected_column_by_position[position]
        for position in bootstrap_prediction_indices
    ]
    # Derived packing metadata below is Trainer-local and is never persisted
    # in Replay.
    batch = {
        "input_ids": torch.tensor([input_ids], dtype=torch.long),
        "position_ids": torch.tensor([position_ids], dtype=torch.long),
        "cu_seqlens": torch.tensor(cu_seqlens, dtype=torch.int32),
        "response_logprobs": torch.tensor(
            response_logprobs,
            dtype=torch.float32,
        ),
        "response_rewards": torch.tensor(
            response_rewards,
            dtype=torch.float32,
        ),
        "response_terminated": torch.tensor(
            response_terminated,
            dtype=torch.bool,
        ),
        "response_truncated": torch.tensor(
            response_truncated,
            dtype=torch.bool,
        ),
        "target_indices": torch.tensor(target_indices, dtype=torch.long),
        "response_sample_indices": torch.tensor(
            response_sample_indices,
            dtype=torch.long,
        ),
        "response_ordinals": torch.tensor(
            response_ordinals,
            dtype=torch.long,
        ),
        "response_counts": torch.tensor(response_counts, dtype=torch.long),
        "bootstrap_sample_indices": torch.tensor(
            bootstrap_sample_indices,
            dtype=torch.long,
        ),
        "selected_positions": torch.tensor(
            selected_positions,
            dtype=torch.long,
        ),
        "response_selected_columns": torch.tensor(
            response_selected_columns,
            dtype=torch.long,
        ),
        "bootstrap_selected_columns": torch.tensor(
            bootstrap_selected_columns,
            dtype=torch.long,
        ),
    }
    if action_discount:
        batch["response_action_ends"] = torch.tensor(response_action_ends, dtype=torch.bool)
    if any(example.raw_advantages is not None for example in examples):
        if any(example.raw_advantages is None for example in examples):
            raise ValueError("Cannot mix JIT and rollout GAE samples in one pack.")
        for name in ("raw_advantages", "returns"):
            batch[name] = torch.tensor(
                [value for example in examples for value in getattr(example, name)],
                dtype=torch.float32,
            )
    return batch


def select_varlen_pack(
    prepared_samples: List[RLSample],
    token_budget: int,
    max_sequences: int,
) -> Tuple[List[RLSample], List[RLSample]]:
    """First-fit a random replay candidate pool after a local length sort."""
    ordered = sorted(
        enumerate(prepared_samples),
        key=lambda item: len(item[1].input_ids),
        reverse=True,
    )
    selected_indices = []
    selected = []
    total_tokens = 0
    for original_index, prepared in ordered:
        length = len(prepared.input_ids)
        if max_sequences > 0 and len(selected) >= max_sequences:
            break
        if total_tokens + length > token_budget:
            continue
        selected_indices.append(original_index)
        selected.append(prepared)
        total_tokens += length

    selected_index_set = set(selected_indices)
    remaining = [
        prepared
        for index, prepared in enumerate(prepared_samples)
        if index not in selected_index_set
    ]
    return selected, remaining


def configure_full_training(model) -> None:
    """Make every policy parameter trainable."""
    for param in model.parameters():
        param.requires_grad = True


def count_parameters(model) -> Tuple[int, int]:
    total = 0
    trainable = 0
    for param in model.parameters():
        numel = param.numel()
        total += numel
        if param.requires_grad:
            trainable += numel
    return total, trainable


def log_parameter_count(model, rank: int = 0) -> None:
    total_params, trainable_params = count_parameters(model)
    if total_params == 0:
        raise RuntimeError("Policy model has no parameters.")
    if trainable_params != total_params:
        raise RuntimeError(
            "Full policy training requires every policy parameter to be "
            f"trainable, got {trainable_params:,} / {total_params:,}."
        )

    if rank == 0:
        print(
            "[train] Parameter count: "
            f"trainable={trainable_params:,} / total={total_params:,} "
            f"({trainable_params / total_params:.4%})"
        )


def move_batch_to_device(batch: Dict, device) -> Dict:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def build_tokenizer(args: argparse.Namespace, log: bool = True):
    if log:
        print(f"[init] Loading tokenizer from {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        local_files_only=True,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        raise ValueError("Tokenizer must define either pad_token or eos_token.")
    return tokenizer


def build_model(args: argparse.Namespace, device, compute_dtype, log: bool = True):
    return _load_training_model(args, device, compute_dtype, log, AutoModelForCausalLM, args.model_path)


def build_critic_backbone(args: argparse.Namespace, device, compute_dtype, log: bool = True):
    saved_backbone = os.path.join(args.model_path, "critic", "backbone")
    source = saved_backbone if os.path.exists(saved_backbone) else args.model_path
    return _load_training_model(args, device, compute_dtype, log, AutoModel, source)


def _load_training_model(args, device, compute_dtype, log, model_class, source):
    if log:
        print(
            f"[init] Loading {model_class.__name__} from {source} "
            f"(storage_device=cpu, storage_dtype={torch.float32}, "
            f"target_device={device}, compute_dtype={compute_dtype})"
        )
    model_kwargs = {
        "dtype": torch.float32,
        "low_cpu_mem_usage": True,
        "local_files_only": True,
        "trust_remote_code": args.trust_remote_code,
    }
    model_kwargs["attn_implementation"] = "flash_attention_2"
    model = model_class.from_pretrained(source, **model_kwargs)
    attention_implementation = getattr(
        model.config,
        "_attn_implementation",
        None,
    )
    if attention_implementation != "flash_attention_2":
        raise RuntimeError(
            "Packed training requires the loaded model to use "
            "flash_attention_2; got "
            f"{attention_implementation!r}."
        )
    model.train()
    model.config.use_cache = False
    if hasattr(model.config, "dtype"):
        model.config.dtype = torch.float32
    if hasattr(model.config, "torch_dtype"):
        model.config.torch_dtype = torch.float32

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    return model


def build_value_head(
    args: argparse.Namespace,
    model,
    device,
) -> Tuple[TokenValueHead | HLGaussValueHead | None, bool]:
    """Build and optionally restore the PPO-only Value Head."""
    if args.rl_algorithm != "ppo":
        return None, False

    hidden_size = getattr(model.config, "hidden_size", None)
    if not isinstance(hidden_size, int) or hidden_size < 1:
        raise ValueError(
            "The policy model config must define a positive integer "
            f"hidden_size; got {hidden_size!r}."
        )
    if getattr(args, "hl_gauss_num_bins", 0):
        # Each rank must start from the same dense head before FSDP shards it.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(args.seed)
            head = HLGaussValueHead(
                hidden_size, mlp_size=args.hl_gauss_mlp_size,
                num_bins=args.hl_gauss_num_bins, v_min=args.hl_gauss_v_min,
                v_max=args.hl_gauss_v_max, sigma=args.hl_gauss_sigma,
            )
        return head.to(device=device), False
    value_head = TokenValueHead(hidden_size=hidden_size, bias=True).to(
        device=device
    )
    loaded = load_value_head_checkpoint(value_head, args.model_path)
    return value_head, loaded


def validate_selected_forward_support(model, args) -> None:
    """Validate model capabilities required by the selected RL forward path."""
    forward_parameters = inspect.signature(model.forward).parameters
    if "logits_to_keep" not in forward_parameters:
        raise RuntimeError(
            f"{args.rl_algorithm.upper()} requires a model forward with "
            "explicit tensor "
            "logits_to_keep support; no full-logits fallback is provided."
        )
    if args.rl_algorithm != "ppo":
        return
    lm_head = getattr(model, "lm_head", None)
    if not isinstance(lm_head, torch.nn.Module):
        raise RuntimeError(
            "PPO requires a model-native lm_head module so the "
            "selected final hidden states can be captured."
        )


def run_selected_causal_lm_forward(
    model,
    *,
    selected_positions: torch.Tensor,
    model_kwargs: Dict[str, Any],
):
    """Run the full CausalLM root and retain only selected logits/hidden."""
    forbidden_keys = {
        "logits_to_keep",
        "use_cache",
        "output_hidden_states",
        "return_dict",
    }
    conflicts = forbidden_keys.intersection(model_kwargs)
    if conflicts:
        raise ValueError(
            "Selected PPO model kwargs contain reserved keys: "
            f"{sorted(conflicts)}"
        )
    input_ids = model_kwargs.get("input_ids")
    if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2:
        raise ValueError("Selected PPO forward requires 2D input_ids.")
    if selected_positions.ndim != 1 or selected_positions.numel() == 0:
        raise ValueError("Selected PPO positions must be a non-empty 1D tensor.")

    captured_lm_head_inputs = []

    def capture_lm_head_input(_module, module_inputs):
        if len(module_inputs) != 1:
            raise RuntimeError(
                "PPO expected the model-native lm_head to receive one "
                "selected hidden-state tensor."
            )
        captured_lm_head_inputs.append(module_inputs[0])

    hook_handle = model.lm_head.register_forward_pre_hook(
        capture_lm_head_input
    )
    try:
        forward_kwargs = {
            **model_kwargs,
            "use_cache": False,
            "output_hidden_states": False,
            "return_dict": True,
            "logits_to_keep": selected_positions,
        }
        if "output_router_logits" in inspect.signature(model.forward).parameters:
            forward_kwargs["output_router_logits"] = False
        outputs = model(**forward_kwargs)
    finally:
        hook_handle.remove()

    if len(captured_lm_head_inputs) != 1:
        raise RuntimeError(
            "PPO selected-position forward requires exactly one "
            "model-native lm_head invocation; got "
            f"{len(captured_lm_head_inputs)}."
        )
    if outputs.hidden_states is not None:
        raise RuntimeError(
            "PPO selected-position forward unexpectedly retained all "
            "model hidden states."
        )
    selected_hidden = captured_lm_head_inputs[0]
    if outputs.logits.ndim != 3 or selected_hidden.ndim != 3:
        raise RuntimeError(
            "Selected PPO logits and hidden states must both be rank-3 tensors."
        )
    expected_prefix = (
        input_ids.shape[0],
        selected_positions.numel(),
    )
    if tuple(outputs.logits.shape[:2]) != expected_prefix:
        raise RuntimeError(
            "Unexpected selected PPO logits shape: "
            f"{tuple(outputs.logits.shape[:2])} != {expected_prefix}"
        )
    if tuple(selected_hidden.shape[:2]) != expected_prefix:
        raise RuntimeError(
            "Unexpected selected PPO hidden shape: "
            f"{tuple(selected_hidden.shape[:2])} != {expected_prefix}"
        )
    return outputs, selected_hidden


def iter_vllm_loadable_weights(name: str, tensor: torch.Tensor):
    """Yield checkpoint-style weights accepted by vLLM's Qwen2-MoE loader.

    Recent Transformers stores routed expert weights as fused 3D parameters:
    ``experts.gate_up_proj`` and ``experts.down_proj``. vLLM's checkpoint
    loader expects the original per-expert HF names and performs its own
    loading into FusedMoE kernel parameters, so we split them before transfer.
    """
    if name.endswith(".mlp.experts.gate_up_proj"):
        prefix = name.removesuffix(".gate_up_proj")
        gate_proj, up_proj = tensor.chunk(2, dim=1)
        for expert_idx in range(tensor.shape[0]):
            yield f"{prefix}.{expert_idx}.gate_proj.weight", gate_proj[expert_idx]
            yield f"{prefix}.{expert_idx}.up_proj.weight", up_proj[expert_idx]
    elif name.endswith(".mlp.experts.down_proj"):
        prefix = name.removesuffix(".down_proj")
        for expert_idx in range(tensor.shape[0]):
            yield f"{prefix}.{expert_idx}.down_proj.weight", tensor[expert_idx]
    else:
        yield name, tensor


def get_vllm_weight_metadata(
    named_parameters,
    *,
    transfer_dtype: torch.dtype | None = None,
):
    """Return names, dtypes, and shapes matching iter_vllm_loadable_weights."""
    names = []
    dtype_names = []
    shapes = []
    for name, param in named_parameters:
        for load_name, load_tensor in iter_vllm_loadable_weights(name, param):
            names.append(load_name)
            metadata_dtype = (
                load_tensor.dtype
                if transfer_dtype is None
                else transfer_dtype
            )
            dtype_names.append(torch_dtype_name(metadata_dtype))
            shapes.append(list(load_tensor.shape))
    return names, dtype_names, shapes


def validate_vllm_policy_weight_names(names: Iterable[str]) -> None:
    forbidden = [
        name
        for name in names
        if "value_head" in name.lower() or "critic" in name.lower()
    ]
    if forbidden:
        raise ValueError(
            "Critic tensors must not be included in the vLLM policy payload: "
            f"{forbidden[:5]}"
        )


def get_transformer_fsdp_group_numels(
    model,
    ignored_parameter_ids: set[int] | None = None,
) -> List[int]:
    """Return bottom-up FSDP2 group sizes before sharding the model."""
    ignored_parameter_ids = ignored_parameter_ids or set()
    assigned_parameter_ids = set()
    group_numels = []
    for layer in model.model.layers:
        layer_parameters = [
            param
            for param in layer.parameters()
            if id(param) not in ignored_parameter_ids
        ]
        group_numels.append(sum(param.numel() for param in layer_parameters))
        assigned_parameter_ids.update(id(param) for param in layer.parameters())
    root_numel = sum(
        param.numel()
        for param in model.parameters()
        if id(param) not in assigned_parameter_ids
    )
    if root_numel > 0:
        group_numels.append(root_numel)
    if not group_numels or any(numel < 1 for numel in group_numels):
        raise RuntimeError("Every policy FSDP group must contain parameters.")
    return group_numels


class FSDPTrainWorker:
    """
    One FSDP2 training worker per GPU; all workers form one FSDP group.
    Rank 0 additionally handles weight transfer to the vLLM engine.
    """

    def __init__(
        self,
        args: argparse.Namespace,
        rank: int,
        fsdp_world_size: int,
        fsdp_master_addr: str,
        fsdp_master_port: int,
        replay_buffer,
    ):
        self.args = args
        self.rank = rank
        self.fsdp_world_size = fsdp_world_size
        self.replay_buffer = replay_buffer
        self.research = None
        if getattr(args, "research_config", None):
            from testForAcceRL.live import recorder_for
            self.research = recorder_for(args, "trainer", rank)
        self.weight_sync_packed_buffer_bytes = (
            args.weight_sync_packed_buffer_bytes
        )
        self.weight_sync_safety_bytes = args.weight_sync_safety_bytes

        wait_for_selected_ray_actor_debugger("trainer", rank)

        os.environ["MASTER_ADDR"] = fsdp_master_addr
        os.environ["MASTER_PORT"] = str(fsdp_master_port)

        if hasattr(torch, "accelerator"):
            torch.accelerator.set_device_index(0)
        else:
            torch.cuda.set_device(0)
        self.device = torch.device("cuda:0")
        dist.init_process_group(backend="nccl", rank=rank, world_size=fsdp_world_size)
        self.trainer_mesh = init_device_mesh(
            "cuda",
            (fsdp_world_size,),
            mesh_dim_names=("trainer",),
        )
        self.loss_pg = self.trainer_mesh.get_group()
        self.ep_pg = self.loss_pg if args.train_ep_size > 1 else None

        set_seed(args.seed + rank)

        self.compute_dtype = pick_dtype(args.dtype)
        local_bf16_supported = torch.tensor(
            int(torch.cuda.is_bf16_supported()),
            device=self.device,
            dtype=torch.int32,
        )
        dist.all_reduce(
            local_bf16_supported,
            op=dist.ReduceOp.MIN,
            group=self.loss_pg,
        )
        if int(local_bf16_supported.item()) != 1:
            raise RuntimeError(
                "Every FSDP trainer GPU must support native bfloat16 training."
            )
        self.compute_dtype_name = torch_dtype_name(self.compute_dtype)
        self.transfer_dtype = self.compute_dtype
        self.transfer_dtype_name = self.compute_dtype_name
        policy_mp_policy = build_policy_mixed_precision_policy(
            self.compute_dtype
        )

        self.tokenizer = build_tokenizer(args, log=rank == 0)
        model = build_model(
            args,
            self.device,
            self.compute_dtype,
            log=rank == 0,
        )
        # Validate selected-logit support for PPO/GRPO forwards and
        # the model-native lm_head needed to capture PPO value features.
        validate_selected_forward_support(model, args)
        configure_full_training(model)
        log_parameter_count(model, rank=rank)
        separate_critic = getattr(args, "separate_critic_backbone", False)

        value_head, value_head_loaded = build_value_head(
            args,
            model,
            self.device,
        )
        value_head_param_names = (
            [name for name, _ in value_head.named_parameters()]
            if value_head is not None
            else []
        )
        policy_total, policy_trainable = count_parameters(model)
        value_total = 0
        value_trainable = 0
        if value_head is not None:
            value_total, value_trainable = count_parameters(value_head)
        if rank == 0 and value_head is not None:
            print(
                "[train] Parameter groups: "
                f"policy_total={policy_total:,} "
                f"policy_trainable={policy_trainable:,} "
                f"value_head_total={value_total:,} "
                f"value_head_trainable={value_trainable:,} "
                f"total_trainable={policy_trainable + value_trainable:,} "
                f"value_head_loaded={value_head_loaded}"
            )

        # vLLM metadata must remain policy-only. Persist names and serialized
        # metadata without retaining pre-FSDP Parameter objects.
        policy_param_names = [name for name, _ in model.named_parameters()]
        self.weight_metadata = get_vllm_weight_metadata(
            model.named_parameters(),
            transfer_dtype=self.transfer_dtype,
        )
        validate_vllm_policy_weight_names(self.weight_metadata[0])
        # Capture the same pre-sharding baseline used by the FSDP capacity
        # model. EP setup below already moves its local expert shards to CUDA.
        local_free_device_bytes, total_device_bytes = torch.cuda.mem_get_info(
            self.device
        )

        expert_parallel_setup: ExpertParallelSetup | None = None
        dispatcher_memory = {
            "balanced_bytes": 0,
            "worst_case_bytes": 0,
        }
        ignored_expert_ids: set[int] = set()
        if args.train_ep_size > 1:
            if args.train_ep_size != self.fsdp_world_size:
                raise ValueError(
                    "The EP PoC requires --train-ep-size to equal "
                    "--fsdp-world-size when EP is enabled"
                )
            assert self.ep_pg is not None
            expert_parallel_setup = install_qwen2_moe_expert_parallel(
                model,
                mesh=self.trainer_mesh,
                group=self.ep_pg,
                device=self.device,
                compute_dtype=self.compute_dtype,
                run_check=True,
            )
            ignored_expert_ids = {
                id(param) for param in expert_parallel_setup.expert_params
            }
            dispatcher_memory = estimate_ep_dispatch_temporary_bytes(
                per_rank_token_budget=args.train_token_budget,
                top_k=int(model.config.num_experts_per_tok),
                hidden_size=int(model.config.hidden_size),
                intermediate_size=int(model.config.moe_intermediate_size),
                ep_size=args.train_ep_size,
                element_size=self.compute_dtype.itemsize,
            )

        dense_group_numels = get_transformer_fsdp_group_numels(
            model,
            ignored_parameter_ids=ignored_expert_ids,
        )
        largest_compute_group_numel = max(dense_group_numels)
        retained_expert_compute_bytes = 0
        if expert_parallel_setup is not None:
            total_local_expert_numel = 0
            largest_local_expert_numel = 0
            for layer, expert_params in (
                expert_parallel_setup.expert_params_by_layer.items()
            ):
                dense_numel = sum(
                    param.numel()
                    for param in layer.parameters()
                    if id(param) not in ignored_expert_ids
                )
                local_expert_numel = sum(
                    param.numel() // args.train_ep_size
                    for param in expert_params
                )
                total_local_expert_numel += local_expert_numel
                largest_local_expert_numel = max(
                    largest_local_expert_numel,
                    local_expert_numel,
                )
                largest_compute_group_numel = max(
                    largest_compute_group_numel,
                    dense_numel + local_expert_numel,
                )
            if not args.gradient_checkpointing:
                # The current eager expert path may retain each differentiable
                # BF16 cast for backward. One layer is already represented by
                # largest_compute_group_numel above.
                retained_expert_compute_bytes = max(
                    total_local_expert_numel - largest_local_expert_numel,
                    0,
                ) * self.compute_dtype.itemsize
        memory_estimate = estimate_fsdp_static_memory_bytes(
            total_parameter_numel=policy_total + value_total,
            largest_fsdp_group_numel=largest_compute_group_numel,
            largest_fp32_group_numel=value_total,
            world_size=self.fsdp_world_size,
            compute_dtype=self.compute_dtype,
            dispatcher_temporary_bytes=dispatcher_memory["worst_case_bytes"],
            retained_compute_bytes=retained_expert_compute_bytes,
        )
        min_free_device_bytes_tensor = torch.tensor(
            local_free_device_bytes,
            device=self.device,
            dtype=torch.int64,
        )
        dist.all_reduce(
            min_free_device_bytes_tensor,
            op=dist.ReduceOp.MIN,
            group=self.loss_pg,
        )
        min_free_device_bytes = int(min_free_device_bytes_tensor.item())
        memory_limit_bytes = get_fsdp_static_memory_limit_bytes(
            min_free_device_bytes,
            self.args.fsdp_static_memory_fraction_limit,
        )
        if self.rank == 0 and not separate_critic:
            print(
                "[train] FSDP precision/memory contract: "
                "storage=float32 optimizer=float32 reduce=float32 "
                f"compute={self.compute_dtype_name} "
                f"transfer={self.transfer_dtype_name} "
                f"estimated_static_peak={memory_estimate['total_bytes'] / 1024**3:.3f}GiB "
                f"persistent={memory_estimate['fp32_parameter_gradient_moment_bytes'] / 1024**3:.3f}GiB "
                f"optimizer_temporary={memory_estimate['optimizer_temporary_bytes'] / 1024**3:.3f}GiB "
                f"largest_compute_group={memory_estimate['largest_compute_group_bytes'] / 1024**3:.3f}GiB "
                f"ep_dispatch_balanced={dispatcher_memory['balanced_bytes'] / 1024**3:.3f}GiB "
                f"ep_dispatch_worst={dispatcher_memory['worst_case_bytes'] / 1024**3:.3f}GiB "
                f"ep_retained_compute={retained_expert_compute_bytes / 1024**3:.3f}GiB "
                f"minimum_free_device={min_free_device_bytes / 1024**3:.3f}GiB "
                f"total_device={total_device_bytes / 1024**3:.3f}GiB "
                f"limit_fraction={self.args.fsdp_static_memory_fraction_limit:.3f}"
            )
        if not separate_critic and memory_estimate["total_bytes"] > memory_limit_bytes:
            raise RuntimeError(
                "Estimated FP32 FSDP/AdamW static peak exceeds the configured "
                "free-GPU-memory limit: "
                f"rank={self.rank} estimated={memory_estimate['total_bytes'] / 1024**3:.3f}GiB "
                f"limit={memory_limit_bytes / 1024**3:.3f}GiB. Increase "
                "--fsdp-world-size or adjust "
                "--fsdp-static-memory-fraction-limit after capacity validation."
            )

        for layer in model.model.layers:
            ignored_params = (
                set(expert_parallel_setup.expert_params_by_layer[layer])
                if expert_parallel_setup is not None
                and layer in expert_parallel_setup.expert_params_by_layer
                else None
            )
            fully_shard(
                layer,
                mesh=self.trainer_mesh,
                mp_policy=policy_mp_policy,
                ignored_params=ignored_params,
            )
        if value_head is not None:
            fully_shard(value_head, mesh=self.trainer_mesh)
        fully_shard(
            model,
            mesh=self.trainer_mesh,
            mp_policy=policy_mp_policy,
            **({"reshard_after_forward": True} if separate_critic else {}),
        )
        if expert_parallel_setup is not None:
            validate_expert_parallel_setup(
                expert_parallel_setup,
                device=self.device,
            )

        self.model = model
        self.value_head = value_head
        self.critic_backbone = None
        self.critic_backbone_params = []
        if separate_critic:
            # Finish sharding the actor before loading the second FP32 backbone.
            critic = build_critic_backbone(args, self.device, self.compute_dtype, log=rank == 0)
            configure_full_training(critic)
            for layer in critic.layers:
                fully_shard(layer, mesh=self.trainer_mesh, mp_policy=policy_mp_policy,
                            reshard_after_forward=True)
            fully_shard(critic, mesh=self.trainer_mesh, mp_policy=policy_mp_policy,
                        reshard_after_forward=True)
            self.critic_backbone = critic
            self.critic_backbone_params = list(critic.named_parameters())
        self.expert_parallel_setup = expert_parallel_setup
        self.expert_parameters = (
            list(expert_parallel_setup.expert_params)
            if expert_parallel_setup is not None
            else []
        )
        fsdp_roots = [self.model]
        if self.critic_backbone is not None:
            fsdp_roots.append(self.critic_backbone)
        if self.value_head is not None:
            fsdp_roots.append(self.value_head)
        fsdp_modules = [
            module
            for root in fsdp_roots
            for module in root.modules()
            if hasattr(module, "set_gradient_divide_factor")
        ]
        if not fsdp_modules:
            raise RuntimeError(
                "The pinned FSDP2 runtime must expose "
                "set_gradient_divide_factor()."
            )
        # Use SUM semantics so dense ReduceScatter and owner-local expert
        # gradients share one global trajectory denominator.
        for module in fsdp_modules:
            module.set_gradient_divide_factor(1.0)
        if self.rank == 0:
            print(
                "[train] FSDP gradient divide factor fixed at 1.0; "
                "Varlen loss uses local trajectory loss sum divided by "
                "global valid trajectory count."
            )
        sharded_params_by_name = dict(self.model.named_parameters())
        self.policy_params = [
            (name, sharded_params_by_name[name])
            for name in policy_param_names
        ]
        if self.value_head is not None:
            sharded_value_params_by_name = dict(
                self.value_head.named_parameters()
            )
            self.value_head_params = [
                (name, sharded_value_params_by_name[name])
                for name in value_head_param_names
            ]
        else:
            self.value_head_params = []
        self.policy_trainable_parameters = list(self.model.parameters())
        self.value_head_parameters = [
            param for _, param in self.value_head_params
        ]
        critic_parameters = [param for _, param in self.critic_backbone_params]
        self.trainable_parameter_list = (
            self.policy_trainable_parameters + critic_parameters + self.value_head_parameters
        )
        self._validate_fp32_parameter_storage()
        self._require_finite_parameters("FSDP initialization parameter check")

        optimizer_groups = [
            {
                "params": self.policy_trainable_parameters,
                "lr": args.learning_rate,
                "group_name": "policy",
            }
        ]
        if critic_parameters:
            optimizer_groups.append({
                "params": critic_parameters,
                "lr": args.learning_rate,
                "group_name": "critic_backbone",
            })
        if self.value_head_parameters:
            optimizer_groups.append(
                {
                    "params": self.value_head_parameters,
                    "lr": getattr(args, "value_head_learning_rate", args.learning_rate),
                    "group_name": "value_head",
                }
            )
        if separate_critic:
            # Largest shards first within each network. Prioritize offloading
            # the new critic's moments to keep the actor close to the baseline.
            by_size = lambda param: local_shard(param).numel()
            offload_order = sorted(critic_parameters, key=by_size, reverse=True)
            offload_order.extend(sorted(self.policy_trainable_parameters, key=by_size, reverse=True))
            offload_order.extend(self.value_head_parameters)
            # Cover simultaneous layer all-gather / prefetch on both networks.
            # With EP, the FSDP-only critic still gathers complete MoE layers.
            critic_max_group = max(
                sum(p.numel() for p in layer.parameters()) for layer in self.critic_backbone.layers
            )
            compute_group_bytes = max(
                memory_estimate["largest_compute_group_bytes"],
                critic_max_group * self.compute_dtype.itemsize,
            )
            workspace = (
                4 * compute_group_bytes + dispatcher_memory["worst_case_bytes"]
                + retained_expert_compute_bytes
            )
            offload, planned, minimum, host_bytes = plan_moment_offload(
                offload_order, memory_limit_bytes, workspace
            )
            # Make every rank take the same failure path before PPO collectives.
            peaks = torch.tensor([planned, minimum, host_bytes], dtype=torch.int64, device=self.device)
            dist.all_reduce(peaks, op=dist.ReduceOp.MAX, group=self.loss_pg)
            max_planned, max_minimum, max_host = peaks.tolist()
            if max_planned > memory_limit_bytes:
                raise RuntimeError(
                    "Two FSDP backbones exceed the configured GPU budget even with all "
                    f"AdamW moments offloaded: minimum={max_minimum / 1024**3:.2f} GiB/rank, "
                    f"limit={memory_limit_bytes / 1024**3:.2f} GiB/rank."
                )
            if rank == 0:
                print(
                    "[train] Separate actor/critic FSDP: FP32 parameters and gradients on GPU, "
                    f"layer compute={self.compute_dtype_name}, "
                    f"max planned static GPU={max_planned / 1024**3:.2f} GiB/rank, "
                    f"max CPU AdamW moments={max_host / 1024**3:.2f} GiB/rank, "
                    f"GPU budget={memory_limit_bytes / 1024**3:.2f} GiB/rank."
                )
            self.optimizer = ShardAdamW(optimizer_groups, offload, weight_decay=args.weight_decay)
        else:
            self.optimizer = torch.optim.AdamW(
                optimizer_groups, weight_decay=args.weight_decay, foreach=False, fused=False,
            )
        self.optimizer.zero_grad(set_to_none=True)

        self.train_micro_step = 0
        self.train_window_step = 0
        self.optimizer_step = 0
        self.published_optimizer_steps: dict[int, int] = {}
        self._ppo_early_stop_state = None
        self._ppo_token_filter_state = None
        self._gradient_precision_validated = False
        self._optimizer_precision_validated = False
        self.ppo_adv_ema_mean: float | None = None
        self.ppo_adv_ema_variance: float | None = None
        self.pending_prepared_samples: List[RLSample] = []
        self._ppo_forward_buffers_validated = False # PPO两次forward安全检查

        # FSDP2 worker rank 0 additionally handles vLLM weight transfer.
        self.transfer_port = None
        self.transfer_master_address = None
        self.model_update_group = None
        print(f"[rank {rank}] FSDP worker ready.")

    def get_rank(self):
        return self.rank

    def get_compute_dtype_name(self) -> str:
        return self.compute_dtype_name

    def get_replay_stats(self):
        return ray.get(self.replay_buffer.get_stats.remote())

    def _reduce_ep_dispatch_metrics(self) -> Dict[str, float]:
        setup = self.expert_parallel_setup
        if setup is None:
            return {}
        local_count_rows = []
        for module in setup.expert_modules:
            stats = module.last_dispatch_stats
            counts = stats.get("local_expert_counts")
            if counts is None:
                return {}
            local_count_rows.append(list(counts))
        local_counts = torch.tensor(
            local_count_rows,
            device=self.device,
            dtype=torch.int64,
        )
        gathered_counts = [
            torch.empty_like(local_counts)
            for _ in range(self.args.train_ep_size)
        ]
        dist.all_gather(gathered_counts, local_counts, group=self.ep_pg)
        global_counts = torch.cat(gathered_counts, dim=1)
        recv_totals = torch.stack(
            [rank_counts.sum() for rank_counts in gathered_counts]
        )
        mean_load = global_counts.double().mean()
        max_load = global_counts.max().double()
        max_mean = (
            max_load / mean_load
            if float(mean_load.item()) > 0.0
            else torch.zeros_like(mean_load)
        )
        recv_mean = recv_totals.double().mean()
        recv_imbalance = (
            recv_totals.max().double() / recv_mean
            if float(recv_mean.item()) > 0.0
            else torch.zeros_like(recv_mean)
        )
        global_send_assignments = int(global_counts.sum().item())
        return {
            "ep_last_forward_assignment_count": float(global_send_assignments),
            "ep_last_forward_load_max_over_mean": float(max_mean.item()),
            "ep_last_forward_recv_max_over_mean": float(
                recv_imbalance.item()
            ),
            "ep_last_forward_zero_expert_fraction": float(
                (global_counts == 0).double().mean().item()
            ),
        }

    def _named_trainable_parameters(self):
        for prefix, named_params in (
            ("policy", self.policy_params),
            ("critic_backbone", self.critic_backbone_params),
            ("value_head", self.value_head_params),
        ):
            for name, param in named_params:
                yield f"{prefix}.{name}", param

    def _validate_fp32_parameter_storage(self) -> None:
        invalid = [
            (name, str(param.dtype))
            for name, param in self._named_trainable_parameters()
            if param.is_floating_point() and param.dtype != torch.float32
        ]
        if invalid:
            raise RuntimeError(
                "FSDP sharded parameters must remain FP32 for AdamW; got "
                f"{invalid[:8]}."
            )

    def _require_finite_parameters(self, context: str) -> None:
        _raise_if_nonfinite_tensors(
            self._named_trainable_parameters(),
            context=context,
        )

    def _validate_fp32_gradients_once(self) -> None:
        if self._gradient_precision_validated:
            return
        present_gradient_count = 0
        invalid = []
        for name, param in self._named_trainable_parameters():
            if param.grad is None:
                continue
            present_gradient_count += 1
            if param.grad.dtype != torch.float32:
                invalid.append((name, str(param.grad.dtype)))
        if present_gradient_count == 0:
            raise RuntimeError("Optimizer window produced no gradients.")
        if invalid:
            raise RuntimeError(
                "FSDP reduced gradients must be FP32 before AdamW; got "
                f"{invalid[:8]}."
            )
        self._gradient_precision_validated = True

    def _validate_fp32_optimizer_state_once(self) -> None:
        if self._optimizer_precision_validated:
            return
        checked_state_count = 0
        invalid = []
        for group in self.optimizer.param_groups:
            for param in group["params"]:
                state = self.optimizer.state.get(param, {})
                for state_name in ("exp_avg", "exp_avg_sq"):
                    state_tensor = state.get(state_name)
                    if state_tensor is None:
                        continue
                    checked_state_count += 1
                    if state_tensor.dtype != torch.float32:
                        invalid.append((state_name, str(state_tensor.dtype)))
        if checked_state_count == 0:
            raise RuntimeError("AdamW created no moment state after a successful step.")
        if invalid:
            raise RuntimeError(
                "AdamW exp_avg/exp_avg_sq must remain FP32; got "
                f"{invalid[:8]}."
            )
        self._optimizer_precision_validated = True

    def _finalize_optimizer_step(self) -> float:
        """Clip and apply one fail-fast BF16 optimizer update."""
        materialize_missing_expert_grads(
            getattr(self, "expert_parameters", ())
        )
        self._validate_fp32_gradients_once()
        self._require_finite_parameters(
            "optimizer pre-step parameter check"
        )

        actor_max_norm = getattr(self.args, "max_grad_norm", 1.0)
        if getattr(self.args, "hl_gauss_num_bins", 0):
            self.last_gradient_norm = torch.nn.utils.clip_grad_norm_(
                self.policy_trainable_parameters, actor_max_norm, error_if_nonfinite=True, foreach=False,
            )
            self.last_critic_gradient_norm = torch.nn.utils.clip_grad_norm_(
                self.value_head_parameters, self.args.critic_max_grad_norm,
                error_if_nonfinite=True, foreach=False,
            )
        else:
            self.last_gradient_norm = torch.nn.utils.clip_grad_norm_(
                self.trainable_parameter_list, actor_max_norm, error_if_nonfinite=True, foreach=False,
            )
        for param_group in self.optimizer.param_groups:
            peak_lr = self.args.learning_rate
            warmup_steps = self.args.lr_warmup_steps
            if param_group.get("group_name") == "value_head":
                peak_lr = getattr(self.args, "value_head_learning_rate", peak_lr)
                warmup_steps = getattr(self.args, "value_head_lr_warmup_steps", warmup_steps)
            param_group["lr"] = self._get_current_lr(
                self.optimizer_step, peak_lr, warmup_steps, self.args.max_steps,
            )

        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self._require_finite_parameters(
            "optimizer post-step parameter check"
        )
        self.optimizer_step += 1
        self._validate_fp32_optimizer_state_once()
        return self.optimizer.param_groups[0]["lr"]

    def _get_current_lr(
        self,
        current_step: int,
        peak_lr: float,
        warmup_steps: int,
        total_steps: int,
        start_step: int = 0,
    ) -> float:
        if current_step < start_step:
            return 0.0

        effective_step = current_step - start_step
        if warmup_steps > 0 and effective_step < warmup_steps:
            return peak_lr * (effective_step / warmup_steps)
        if getattr(self.args, "lr_scheduler", "cosine") == "constant_with_warmup":
            return peak_lr

        decay_steps = total_steps - start_step - warmup_steps
        if decay_steps <= 0:
            return peak_lr

        progress = (effective_step - warmup_steps) / decay_steps
        progress = min(max(progress, 0.0), 1.0)
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return peak_lr * cosine_decay

    def close(self):
        if dist.is_initialized():
            dist.destroy_process_group()

    def _prepare_rl_sample(self, sample: RLSample) -> RLSample | None:
        algorithm_matches = (
            self.args.rl_algorithm == "ppo" and isinstance(sample, RawPPOSample)
        ) or (
            self.args.rl_algorithm == "grpo" and isinstance(sample, GRPOSample)
        )
        if not algorithm_matches or len(sample.input_ids) > self.args.max_length:
            return None
        if isinstance(sample, RawPPOSample):
            rollout_gae = getattr(self.args, "ppo_gae_mode", "jit") == "rollout"
            if (sample.raw_advantages is not None) != rollout_gae:
                raise ValueError("Replay PPO targets do not match --ppo-gae-mode.")
        return sample

    def _collate_prepared_rl_samples(
        self,
        prepared_samples: List[RLSample],
        *,
        move_to_device: bool = True,
    ) -> Dict[str, torch.Tensor]:
        if self.args.rl_algorithm == "ppo":
            batch = _make_ppo_varlen_batch_unchecked(
                prepared_samples,
                action_discount=getattr(self.args, "pbrs_reward", False),
            )
        else:
            batch = make_grpo_varlen_batch(prepared_samples)
        if move_to_device:
            batch = move_batch_to_device(batch, self.device)
        return batch

    def _version_lag_stats(
        self,
        samples: List[RLSample],
        trainer_optimizer_step: int,
    ) -> Tuple[float, int]:
        lag_sum = sum(
            max(
                trainer_optimizer_step
                - self.published_optimizer_steps[sample.behavior_version],
                0,
            )
            for sample in samples
        )
        return float(lag_sum), len(samples)

    def _select_varlen_pack(
        self,
    ) -> List[RLSample]:
        """Select a length-aware pack and retain non-selected candidates."""
        if not self.pending_prepared_samples:
            return []

        selected, remaining = select_varlen_pack(
            self.pending_prepared_samples,
            token_budget=self.args.train_token_budget,
            max_sequences=self.args.train_max_sequences_per_pack,
        )

        if not selected:
            longest = max(
                len(sample.input_ids)
                for sample in self.pending_prepared_samples
            )
            raise RuntimeError(
                "No replay sample fits in --train-token-budget: "
                f"longest_pending={longest} budget={self.args.train_token_budget}"
            )

        self.pending_prepared_samples = remaining
        return selected

    def _wait_for_replay_warmup(self) -> Dict[str, int]:
        """Wait for the configured replay warmup before sampling a window."""
        replay_stats = self.get_replay_stats()
        research_wait_start = time.monotonic_ns()
        warmup_deadline = None
        if self.args.replay_sample_timeout_seconds > 0:
            warmup_deadline = time.monotonic() + self.args.replay_sample_timeout_seconds
        while replay_stats["size"] < self.args.min_replay_size_per_rank:
            if warmup_deadline is not None and time.monotonic() >= warmup_deadline:
                raise TimeoutError(
                    "Timed out waiting for replay warmup: "
                    f"rank={self.rank} size={replay_stats['size']} "
                    f"min_replay_size_per_rank={self.args.min_replay_size_per_rank} "
                    f"stats={replay_stats}"
                )
            time.sleep(self.args.replay_wait_sleep_seconds)
            replay_stats = self.get_replay_stats()

        if self.research is not None:
            self.research.emit("trainer_data_wait", phase="warmup", seconds=(time.monotonic_ns() - research_wait_start) / 1e9)
        return replay_stats

    def _sample_fixed_episode_batch(self) -> List[RLSample]:
        """Select exactly this rank's episode-use quota, before any packing."""
        self._wait_for_replay_warmup()
        quota = self.args.global_batch_size // self.fsdp_world_size
        collected = []
        deadline = None
        if self.args.replay_sample_timeout_seconds > 0:
            deadline = time.monotonic() + self.args.replay_sample_timeout_seconds
        while len(collected) < quota:
            fetch_start = time.monotonic_ns()
            sampled = ray.get(self.replay_buffer.sample.remote(quota - len(collected)))
            if self.research is not None:
                self.research.emit("trainer_data_wait", phase="sample_rpc", seconds=(time.monotonic_ns() - fetch_start) / 1e9)
            accepted = 0
            for sample in sampled:
                prepared = self._prepare_rl_sample(sample)
                if self.research is not None:
                    self.research.emit("trainer_sample_prepared", sample_id=sample.telemetry_id,
                        response_tokens=sum(end - start for start, end in sample.response_spans),
                        accepted=prepared is not None)
                if prepared is not None:
                    collected.append(prepared)
                    accepted += 1
            if len(collected) == quota:
                break
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(
                    "Timed out sampling the fixed episode batch: "
                    f"rank={self.rank} collected={len(collected)} quota={quota}"
                )
            if accepted == 0:
                time.sleep(self.args.replay_wait_sleep_seconds)
        return collected

    def _next_varlen_cpu_pack(
        self,
        trainer_optimizer_step: int,
    ) -> PreparedVarlenPack:
        """Prepare one Varlen pack for the legacy fixed-pack mode."""
        replay_stats = self._wait_for_replay_warmup()
        candidate_target = self.args.train_pack_candidate_pool_size
        deadline = None
        if self.args.replay_sample_timeout_seconds > 0:
            deadline = time.monotonic() + self.args.replay_sample_timeout_seconds

        while not self.pending_prepared_samples:
            research_fetch_start = time.monotonic_ns()
            sampled = ray.get(self.replay_buffer.sample.remote(candidate_target))
            if self.research is not None:
                self.research.emit("trainer_data_wait", phase="sample_rpc", seconds=(time.monotonic_ns() - research_fetch_start) / 1e9)
            replay_stats = self.get_replay_stats()
            for sample in sampled:
                prepared_sample = self._prepare_rl_sample(sample)
                if self.research is not None:
                    self.research.emit("trainer_sample_prepared", sample_id=sample.telemetry_id,
                        response_tokens=sum(end - start for start, end in sample.response_spans),
                        accepted=prepared_sample is not None)
                if prepared_sample is None:
                    continue
                self.pending_prepared_samples.append(prepared_sample)
            if self.pending_prepared_samples:
                break
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(
                    "Timed out waiting for valid replay candidates: "
                    f"rank={self.rank} target={candidate_target} "
                    f"stats={replay_stats}"
                )
            time.sleep(self.args.replay_wait_sleep_seconds)
            if self.research is not None:
                self.research.emit("trainer_data_wait", phase="empty_replay_sleep", seconds=self.args.replay_wait_sleep_seconds)

        collected = self._select_varlen_pack()
        return self._make_prepared_varlen_pack(collected, trainer_optimizer_step)

    def _make_prepared_varlen_pack(
        self, collected: List[RLSample], trainer_optimizer_step: int,
    ) -> PreparedVarlenPack:
        """Collate real samples while preserving targets and telemetry."""
        batch = self._collate_prepared_rl_samples(
            collected,
            move_to_device=False,
        )
        total_token_count = int(batch["input_ids"].numel())
        valid_token_count = int(batch["target_indices"].numel())
        # Immutable PPO/GRPO samples each contain at least one response token,
        # so every collected sample contributes one valid trajectory.
        valid_trajectory_count = len(collected)
        max_seqlen = max(len(sample.input_ids) for sample in collected)
        version_lag_sum, sample_count = self._version_lag_stats(
            collected,
            trainer_optimizer_step,
        )
        return PreparedVarlenPack(
            batch=batch,
            total_token_count=total_token_count,
            valid_token_count=valid_token_count,
            max_seqlen=max_seqlen,
            version_lag_sum=version_lag_sum,
            sample_count=sample_count,
            valid_trajectory_count=valid_trajectory_count,
            telemetry_samples=tuple((sample.telemetry_id, sample.created_monotonic_ns,
                                     sum(end - start for start, end in sample.response_spans)) for sample in collected)
                              if self.research is not None else (),
        )

    def _compute_rl_loss(
        self,
        batch: Dict[str, torch.Tensor],
        *,
        max_seqlen: int,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        target_indices = batch["target_indices"]
        prediction_indices = target_indices - 1
        valid_sample_indices = batch["response_sample_indices"]
        valid_labels = batch["input_ids"][0, target_indices]
        model_kwargs = {
            "input_ids": batch["input_ids"],
            "position_ids": batch["position_ids"],
            "attention_mask": None,
            "use_cache": False,
            "cu_seq_lens_q": batch["cu_seqlens"],
            "cu_seq_lens_k": batch["cu_seqlens"],
            "max_length_q": int(max_seqlen),
            "max_length_k": int(max_seqlen),
        }
        model_type = str(getattr(self.model.config, "model_type", ""))
        if "moe" in model_type or hasattr(self.model.config, "num_experts"):
            model_kwargs["output_router_logits"] = False

        outputs = self.model(
            **model_kwargs,
            logits_to_keep=prediction_indices,
        )
        valid_logits = outputs.logits.squeeze(0)
        valid_token_log_probs = _compute_token_logprobs_fp32(
            valid_logits,
            valid_labels,
        )
        valid_old_token_log_probs = batch["response_logprobs"].to(
            torch.float32
        )

        # Ratio-based RL objectives are numerically sensitive. Keep the
        # subtraction, exponentiation, clipping/gating, and KL construction in
        # FP32 even though the model forward and logits use BF16.
        valid_old_token_log_probs = valid_old_token_log_probs.float()
        valid_log_ratio = valid_token_log_probs - valid_old_token_log_probs
        valid_ratio = torch.exp(valid_log_ratio)

        raw_valid_adv = batch["sample_advantages"][valid_sample_indices].to(
            torch.float32
        )
        valid_adv = raw_valid_adv

        if self.args.clip_mode == "ppo":
            surr1 = valid_ratio * valid_adv
            surr2 = torch.clamp(
                valid_ratio,
                1.0 - self.args.clip_eps,
                1.0 + self.args.clip_eps,
            ) * valid_adv
            valid_objective = torch.minimum(surr1, surr2)
        elif self.args.clip_mode == "gipo":
            r_detach = valid_ratio.clamp_min(1e-9).detach()
            coeff = torch.exp(
                -0.5 * (torch.log(r_detach) / self.args.gipo_sigma) ** 2
            )
            valid_objective = valid_ratio * valid_adv * coeff
        elif self.args.clip_mode == "sapo":
            r = valid_ratio.clamp(1e-6, 1e6)
            tau_pos = torch.full_like(valid_adv, self.args.sapo_tau_pos)
            tau_neg = torch.full_like(valid_adv, self.args.sapo_tau_neg)
            tau = torch.where(valid_adv > 0, tau_pos, tau_neg)
            gate = torch.sigmoid(tau * (r - 1.0)) * (4.0 / tau)
            valid_objective = gate * valid_adv
        else:
            raise ValueError(f"Unsupported clip_mode: {self.args.clip_mode}")

        sample_count = int(batch["sample_advantages"].numel())
        policy_trajectory_sum, _, valid_trajectory_count = (
            sum_token_values_by_trajectory(
                -valid_objective.float(),
                valid_sample_indices,
                sample_count,
            )
        )
        old_new_kl_k3 = valid_ratio - 1.0 - valid_log_ratio
        (
            old_new_kl_k3_trajectory_sum,
            old_new_kl_k3_token_sum,
            _,
        ) = sum_token_values_by_trajectory(
            old_new_kl_k3.float(),
            valid_sample_indices,
            sample_count,
        )
        loss = policy_trajectory_sum + (
            self.args.old_new_kl_coef * old_new_kl_k3_trajectory_sum
        )
        _raise_if_nonfinite_tensors(
            [
                ("old_logprobs", valid_old_token_log_probs),
                ("advantages", valid_adv),
                ("ratio", valid_ratio),
                ("old_new_kl", old_new_kl_k3),
                ("loss", loss),
            ],
            context="GRPO forward/loss",
        )
        with torch.no_grad():
            if self.args.clip_mode == "ppo":
                clipped_mask = (
                    (valid_ratio < (1.0 - self.args.clip_eps))
                    | (valid_ratio > (1.0 + self.args.clip_eps))
                )
                ppo_clip_count = clipped_mask.sum().float()
            else:
                ppo_clip_count = policy_trajectory_sum.new_zeros(())

            reduction_stats = GRPOReductionStats(
                policy_trajectory_sum=policy_trajectory_sum,
                old_new_kl_k3_trajectory_sum=(
                    old_new_kl_k3_trajectory_sum
                ),
                old_new_kl_k3_token_sum=old_new_kl_k3_token_sum,
                ppo_clip_count=ppo_clip_count,
                valid_trajectory_count=valid_trajectory_count,
            ).pack()
        return loss, {"reduction_stats": reduction_stats}

    @staticmethod
    def _ppo_packed_forward_kwargs(
        batch: Dict[str, torch.Tensor], max_seqlen: int,
    ) -> Dict[str, Any]:
        return {
            "input_ids": batch["input_ids"],
            "position_ids": batch["position_ids"],
            "attention_mask": None,
            "cu_seq_lens_q": batch["cu_seqlens"],
            "cu_seq_lens_k": batch["cu_seqlens"],
            "max_length_q": int(max_seqlen),
            "max_length_k": int(max_seqlen),
        }

    def _forward_separate_critic(
        self,
        batch: Dict[str, torch.Tensor],
        model_kwargs: Dict[str, Any],
    ) -> PPOValueView:
        output = self.critic_backbone(
            **model_kwargs, use_cache=False, return_dict=True, output_hidden_states=False,
        )
        selected_hidden = output.last_hidden_state[:, batch["selected_positions"]]
        return self._ppo_value_view(batch, selected_hidden)

    def _ppo_value_view(
        self, batch: Dict[str, torch.Tensor], selected_hidden: torch.Tensor,
    ) -> PPOValueView:
        bootstrap_sample_indices = batch["bootstrap_sample_indices"]
        bootstrap_columns = batch["bootstrap_selected_columns"]
        response_hidden = selected_hidden[0, batch["response_selected_columns"]]
        if bootstrap_columns.numel() > 0:
            bootstrap_hidden = selected_hidden[0, bootstrap_columns]
        else:
            bootstrap_hidden = response_hidden.new_empty(
                (0, response_hidden.shape[-1])
            )
        all_value_hidden = torch.cat(
            (response_hidden, bootstrap_hidden),
            dim=0,
        )
        prediction = self.value_head(all_value_hidden)
        value_logits = None
        if getattr(self.args, "hl_gauss_num_bins", 0):
            value_logits = prediction
            prediction = self.value_head.decode(value_logits)
        all_values = prediction
        response_value_count = int(response_hidden.shape[0])
        current_values = all_values[:response_value_count]
        sample_count = int(batch["response_counts"].numel())
        bootstrap_values = torch.zeros(
            sample_count,
            device=all_values.device,
            dtype=torch.float32,
        )
        bootstrap_mask = torch.zeros(
            sample_count,
            device=all_values.device,
            dtype=torch.bool,
        )
        if bootstrap_sample_indices.numel() > 0:
            bootstrap_values[bootstrap_sample_indices] = all_values[
                response_value_count:
            ]
            bootstrap_mask[bootstrap_sample_indices] = True
        return PPOValueView(
            current_values=current_values,
            rewards=batch["response_rewards"].float(),
            terminated=batch["response_terminated"],
            truncated=batch["response_truncated"],
            response_sample_indices=batch["response_sample_indices"],
            response_ordinals=batch["response_ordinals"],
            response_counts=batch["response_counts"],
            bootstrap_values=bootstrap_values,
            bootstrap_mask=bootstrap_mask,
            action_end_mask=batch.get("response_action_ends"),
            value_logits=value_logits[:response_value_count] if value_logits is not None else None,
        )

    def _forward_ppo_token_view(
        self,
        batch: Dict[str, torch.Tensor],
        *,
        max_seqlen: int,
        frozen_critic_rng: FrozenPPOTargets | None = None,
    ) -> PPOFlatTokenView:
        if self.value_head is None:
            raise RuntimeError("PPO forward requires an initialized Value Head.")
        model_kwargs = self._ppo_packed_forward_kwargs(batch, max_seqlen)
        if getattr(self, "critic_backbone", None) is None:
            outputs, selected_hidden = run_selected_causal_lm_forward(
                self.model, selected_positions=batch["selected_positions"],
                model_kwargs=model_kwargs,
            )
            logits = outputs.logits
            valid_logits = logits[0, batch["response_selected_columns"]]
            values = self._ppo_value_view(batch, selected_hidden)
        else:
            if frozen_critic_rng is None:
                values = self._forward_separate_critic(batch, model_kwargs)
            else:
                # Replay the critic prepass including dropout. Actor random
                # draws continue independently across the optimizer window.
                devices = [self.device] if self.device.type == "cuda" else []
                with torch.random.fork_rng(devices=devices):
                    self._restore_ppo_rng_state(
                        self.device, frozen_critic_rng.cpu_rng_state,
                        frozen_critic_rng.cuda_rng_state,
                    )
                    values = self._forward_separate_critic(batch, model_kwargs)
            outputs = self.model(
                **model_kwargs, logits_to_keep=batch["target_indices"] - 1,
                use_cache=False, return_dict=True, output_hidden_states=False,
            )
            logits = outputs.logits
            valid_logits = logits[0]

        policy_entropy = None
        if torch.is_grad_enabled() and getattr(self.args, "monitor_policy_entropy", False):
            policy_entropy = _compute_policy_entropy_sum(valid_logits, self.args.infer_temperature)
        current_logprobs = _compute_token_logprobs_fp32(
            valid_logits, batch["input_ids"][0, batch["target_indices"]],
        )
        model_outputs_finite = None
        if getattr(self.args, "token_level_filter", False):
            # Check before masking: a nonfinite softmax/model graph cannot
            # be repaired by multiplying its direct token loss by zero.
            finite_chunks = [
                torch.isfinite(chunk).all()
                for chunk in logits.detach().reshape(-1).split(1 << 24)
            ]
            finite_chunks.append(torch.isfinite(values.current_values.detach()).all())
            finite_chunks.append(torch.isfinite(values.bootstrap_values.detach()).all())
            model_outputs_finite = torch.stack(finite_chunks).all()
        return PPOFlatTokenView(
            current_logprobs=current_logprobs,
            old_logprobs=batch["response_logprobs"].float(),
            **vars(values),
            model_outputs_finite=model_outputs_finite,
            policy_entropy=policy_entropy,
        )

    @staticmethod
    def _validate_ppo_flat_token_view(view: PPOFlatTokenView) -> None:
        num_tokens = int(view.current_logprobs.numel())
        sample_count = int(view.response_counts.numel())
        if num_tokens <= 0 or sample_count <= 0:
            raise RuntimeError("PPO flat token view must contain tokens and samples.")
        flat_fields = {
            "current_logprobs": view.current_logprobs,
            "old_logprobs": view.old_logprobs,
            "current_values": view.current_values,
            "rewards": view.rewards,
            "terminated": view.terminated,
            "truncated": view.truncated,
            "response_sample_indices": view.response_sample_indices,
            "response_ordinals": view.response_ordinals,
        }
        if view.action_end_mask is not None:
            flat_fields["action_end_mask"] = view.action_end_mask
            if view.action_end_mask.dtype != torch.bool:
                raise RuntimeError("PPO action end mask must use bool dtype.")
        for name, tensor in flat_fields.items():
            if tensor.ndim != 1 or tensor.numel() != num_tokens:
                raise RuntimeError(
                    f"PPO flat field {name} must have shape [{num_tokens}]."
                )
        if view.response_counts.ndim != 1:
            raise RuntimeError("PPO response_counts must be one-dimensional.")
        if view.bootstrap_values.shape != (sample_count,):
            raise RuntimeError("PPO bootstrap_values must have shape [samples].")
        if view.bootstrap_mask.shape != (sample_count,):
            raise RuntimeError("PPO bootstrap_mask must have shape [samples].")
        if view.bootstrap_mask.dtype != torch.bool:
            raise RuntimeError("PPO bootstrap_mask must use bool dtype.")
        if view.terminated.dtype != torch.bool or view.truncated.dtype != torch.bool:
            raise RuntimeError("PPO boundary fields must use bool dtype.")
        if view.terminated.logical_and(view.truncated).any():
            raise RuntimeError("PPO tokens cannot terminate and truncate together.")
        if view.response_counts.le(0).any():
            raise RuntimeError("Every PPO sample must contain a response token.")
        if int(view.response_counts.sum().item()) != num_tokens:
            raise RuntimeError("PPO response counts do not match flat token count.")
        if (
            view.response_sample_indices.min().item() < 0
            or view.response_sample_indices.max().item() >= sample_count
        ):
            raise RuntimeError("PPO response sample index is out of range.")
        expected_counts = view.response_counts[
            view.response_sample_indices
        ]
        if (
            view.response_ordinals.lt(0).any()
            or view.response_ordinals.ge(expected_counts).any()
        ):
            raise RuntimeError("PPO response ordinal is out of range.")
        actual_counts = torch.bincount(
            view.response_sample_indices.long(),
            minlength=sample_count,
        )
        if not torch.equal(actual_counts, view.response_counts.long()):
            raise RuntimeError(
                "PPO response sample indices do not match response counts."
            )
        dense_width = int(view.response_counts.max().item())
        timeline_keys = (
            view.response_sample_indices.long() * dense_width
            + view.response_ordinals.long()
        )
        if torch.unique(timeline_keys).numel() != num_tokens:
            raise RuntimeError("PPO response timeline coordinates must be unique.")

    @staticmethod
    def _validate_ppo_boundary_layout(view: PPOFlatTokenView) -> None:
        expected_final = view.response_ordinals.eq(
            view.response_counts[view.response_sample_indices] - 1
        )
        boundaries = view.terminated.logical_or(view.truncated)
        if not torch.equal(boundaries, expected_final):
            raise RuntimeError(
                "Every PPO sample must have exactly one boundary on its "
                "final response token."
            )
        if (
            view.action_end_mask is not None
            and (expected_final & ~view.action_end_mask).any()
        ):
            raise RuntimeError("Every PPO episode boundary must end an action.")
        final_truncated = torch.zeros_like(view.bootstrap_mask)
        final_sample_indices = view.response_sample_indices[expected_final]
        final_truncated[final_sample_indices] = (
            view.truncated[expected_final]
        )
        if not torch.equal(view.bootstrap_mask, final_truncated):
            raise RuntimeError(
                "PPO bootstrap mask must exactly match truncated samples."
            )

    def _compute_ppo_raw_targets_unchecked(
        self,
        view: PPOValueView,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute targets for a CPU-validated, internally derived view."""
        sample_count = int(view.response_counts.numel())
        dense_width = int(view.response_counts.max().item())
        dense_valid_mask = (
            torch.arange(
                dense_width,
                device=view.response_counts.device,
            ).unsqueeze(0)
            < view.response_counts.unsqueeze(1)
        )
        dense_values = view.current_values.new_zeros(
            (sample_count, dense_width)
        )
        dense_values[
            view.response_sample_indices,
            view.response_ordinals,
        ] = view.current_values
        dense_rewards = dense_values.new_zeros(dense_values.shape)
        dense_terminated = torch.zeros_like(
            dense_valid_mask,
            dtype=torch.bool,
        )
        dense_truncated = torch.zeros_like(
            dense_valid_mask,
            dtype=torch.bool,
        )
        dense_rewards[
            view.response_sample_indices,
            view.response_ordinals,
        ] = view.rewards
        dense_terminated[
            view.response_sample_indices,
            view.response_ordinals,
        ] = view.terminated
        dense_truncated[
            view.response_sample_indices,
            view.response_ordinals,
        ] = view.truncated
        dense_action_end_mask = None
        if view.action_end_mask is not None:
            dense_action_end_mask = torch.zeros_like(dense_valid_mask)
            dense_action_end_mask[
                view.response_sample_indices,
                view.response_ordinals,
            ] = view.action_end_mask
        dense_advantages, dense_returns, _ = (
            _compute_batched_token_gae_unchecked(
                rewards=dense_rewards,
                baseline_values=dense_values,
                valid_mask=dense_valid_mask,
                terminated=dense_terminated,
                truncated=dense_truncated,
                bootstrap_values=view.bootstrap_values,
                gamma=self.args.gae_gamma,
                gae_lambda=self.args.gae_lambda,
                action_end_mask=dense_action_end_mask,
            )
        )
        if view.value_logits is not None:
            # The critic target is an observed discounted return, independent of the head.
            continue_trace = dense_valid_mask & ~(dense_terminated | dense_truncated)
            dense_returns = _parallel_reverse_affine_scan(
                dense_rewards, continue_trace.to(dense_rewards.dtype) * self.args.gae_gamma,
            )
        raw_advantages = dense_advantages[
            view.response_sample_indices,
            view.response_ordinals,
        ]
        returns = dense_returns[
            view.response_sample_indices,
            view.response_ordinals,
        ]
        return raw_advantages.float().detach(), returns.float().detach()

    @staticmethod
    def _capture_ppo_rng_state(device: torch.device) -> Tuple[
        torch.Tensor,
        torch.Tensor | None,
    ]:
        cpu_rng_state = torch.get_rng_state().clone()
        cuda_rng_state = None
        if device.type == "cuda":
            cuda_rng_state = torch.cuda.get_rng_state(device).clone()
        return cpu_rng_state, cuda_rng_state

    @staticmethod
    def _restore_ppo_rng_state(
        device: torch.device,
        cpu_rng_state: torch.Tensor,
        cuda_rng_state: torch.Tensor | None,
    ) -> None:
        torch.set_rng_state(cpu_rng_state)
        if device.type == "cuda":
            if cuda_rng_state is None:
                raise RuntimeError("Frozen PPO target is missing CUDA RNG state.")
            torch.cuda.set_rng_state(cuda_rng_state, device)

    @staticmethod
    def _finalize_ppo_advantage_moments(
        moments: torch.Tensor,
        *,
        expected_count: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if moments.shape != (3,) or moments.dtype != torch.float64:
            raise ValueError(
                "PPO advantage moments must be a three-element FP64 tensor."
            )
        global_sum, global_sq_sum, global_count = moments
        advantage_count = int(global_count.item())
        if advantage_count != expected_count:
            raise RuntimeError(
                "Global PPO advantage count does not match the optimizer-window "
                "valid response-token count: "
                f"{advantage_count} != {expected_count}."
            )
        if advantage_count <= 0:
            raise RuntimeError("Global PPO advantage count must be positive.")
        mean = global_sum / global_count
        variance = (
            global_sq_sum / global_count - mean.square()
        ).clamp_min(0.0)
        return mean, variance.sqrt()

    @staticmethod
    def _normalize_ppo_advantages(
        raw_advantages: torch.Tensor,
        *,
        mean: torch.Tensor,
        std: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        if mean.ndim != 0 or std.ndim != 0:
            raise ValueError("PPO advantage mean and std must be scalars.")
        return (
            raw_advantages.detach().float()
            - mean.to(device=raw_advantages.device, dtype=torch.float32)
        ) / (
            std.to(device=raw_advantages.device, dtype=torch.float32)
            + float(eps)
        )

    @staticmethod
    def _freeze_ppo_targets(
        raw_advantages: torch.Tensor,
        returns: torch.Tensor,
        *,
        cpu_rng_state: torch.Tensor,
        cuda_rng_state: torch.Tensor | None,
    ) -> FrozenPPOTargets:
        return FrozenPPOTargets(
            raw_advantages=raw_advantages.detach().float().cpu().contiguous(),
            returns=returns.detach().float().cpu().contiguous(),
            cpu_rng_state=cpu_rng_state.detach().cpu().clone(),
            cuda_rng_state=(
                cuda_rng_state.detach().cpu().clone()
                if cuda_rng_state is not None
                else None
            ),
        )

    @staticmethod
    def _validate_frozen_ppo_targets(
        view: PPOFlatTokenView,
        targets: FrozenPPOTargets,
    ) -> None:
        expected_shape = view.current_values.shape
        if (
            targets.raw_advantages.shape != expected_shape
            or targets.returns.shape != expected_shape
        ):
            raise RuntimeError(
                "Frozen PPO advantages and returns must match the current "
                f"value shape {tuple(expected_shape)}."
            )

    def _observe_ppo_raw_kl(self, view: PPOFlatTokenView) -> None:
        monitor = getattr(self, "_ppo_raw_kl_state", None)
        if monitor is not None:
            # Keep diagnostics independent of the safe, masked policy
            # log-ratio. Both estimators see every response token.
            raw_logratio = (
                view.current_logprobs.detach().double()
                - view.old_logprobs.detach().double()
            )
            monitor.observe(raw_logratio)

    def _ppo_window_should_stop(self, view: PPOFlatTokenView) -> bool:
        guard = getattr(self, "_ppo_early_stop_state", None)
        if guard is None:
            return False
        guard.observe(view.current_logprobs, view.old_logprobs, group=self.loss_pg)
        return guard.stop_ppo

    def _zero_ppo_loss(self, view: PPOFlatTokenView) -> Tuple[torch.Tensor, torch.Tensor]:
        # Every FSDP root participates in backward for a discarded joint update.
        value_output = view.current_values if view.value_logits is None else view.value_logits
        return (
            graph_zero(view.current_logprobs, value_output, view.bootstrap_values),
            PPOReductionStats.zeros(self.device),
        )

    def _compute_ppo_loss_from_targets_unchecked(
        self,
        view: PPOFlatTokenView,
        *,
        raw_advantages: torch.Tensor,
        actor_advantages: torch.Tensor,
        returns: torch.Tensor,
        check_early_stop: bool = True,
        critic_token_scale: float | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute loss for targets derived from a validated PPO pack."""
        if check_early_stop:
            self._observe_ppo_raw_kl(view)
            if self._ppo_window_should_stop(view):
                return self._zero_ppo_loss(view)
        raw_advantages = raw_advantages.detach().float()
        actor_advantages = actor_advantages.detach().float()
        returns = returns.detach().float()

        token_filter = getattr(self, "_ppo_token_filter_state", None)
        keep = None
        current_logprobs = view.current_logprobs.float()
        old_logprobs = view.old_logprobs.float()
        # Preserve the original differentiable ratio for KL regularization.
        # The token filter only masks the policy objective below.
        raw_log_ratio = current_logprobs - old_logprobs
        if token_filter is not None:
            keep = token_filter.observe(view.current_logprobs, view.old_logprobs)
            finite_inputs = [
                torch.isfinite(tensor).all()
                for tensor in (
                    view.current_values, view.bootstrap_values,
                    raw_advantages, actor_advantages[keep], returns,
                )
            ]
            if view.model_outputs_finite is not None:
                finite_inputs.append(view.model_outputs_finite)
            if not torch.stack(finite_inputs).all():
                token_filter.invalidate()
                return self._zero_ppo_loss(view)
            if not (torch.isfinite(current_logprobs) & torch.isfinite(old_logprobs)).all():
                return self._zero_ppo_loss(view)
            # Sanitize the policy path before subtraction/exp, preserving
            # token positions and the original trajectory denominators.
            current_logprobs = torch.where(keep, current_logprobs, 0.0)
            old_logprobs = torch.where(keep, old_logprobs, 0.0)
            actor_advantages = torch.where(keep, actor_advantages, 0.0)

        valid_log_ratio = current_logprobs - old_logprobs
        valid_ratio = torch.exp(valid_log_ratio)
        if self.args.clip_mode == "ppo":
            surrogate_1 = valid_ratio * actor_advantages
            surrogate_2 = torch.clamp(
                valid_ratio,
                1.0 - self.args.clip_eps,
                1.0 + self.args.clip_eps,
            ) * actor_advantages
            valid_objective = torch.minimum(surrogate_1, surrogate_2)
            clipped_mask = (
                (valid_ratio < 1.0 - self.args.clip_eps)
                | (valid_ratio > 1.0 + self.args.clip_eps)
            )
        elif self.args.clip_mode == "gipo":
            ratio_detached = valid_ratio.clamp_min(1e-9).detach()
            coefficient = torch.exp(
                -0.5
                * (torch.log(ratio_detached) / self.args.gipo_sigma) ** 2
            )
            valid_objective = (
                valid_ratio * actor_advantages * coefficient
            )
            clipped_mask = torch.zeros_like(valid_ratio, dtype=torch.bool)
        elif self.args.clip_mode == "sapo":
            ratio = valid_ratio.clamp(1e-6, 1e6)
            tau = torch.where(
                actor_advantages > 0,
                torch.full_like(actor_advantages, self.args.sapo_tau_pos),
                torch.full_like(actor_advantages, self.args.sapo_tau_neg),
            )
            gate = torch.sigmoid(tau * (ratio - 1.0)) * (4.0 / tau)
            valid_objective = gate * actor_advantages
            clipped_mask = torch.zeros_like(valid_ratio, dtype=torch.bool)
        else:
            raise ValueError(f"Unsupported clip_mode: {self.args.clip_mode}")

        sample_count = int(view.response_counts.numel())
        (
            policy_trajectory_sum,
            _,
            valid_trajectory_count,
        ) = sum_token_values_by_trajectory(
            -valid_objective.float(),
            view.response_sample_indices,
            sample_count,
        )
        residuals = returns.detach().float() - view.current_values.float()
        squared_error = residuals.square()
        if view.value_logits is None:
            value_loss_tokens = 0.5 * squared_error
        else:
            value_loss_tokens = self.value_head.loss(view.value_logits, returns)
        value_loss_trajectory_sum, value_loss_token_sum, _ = (
            sum_token_values_by_trajectory(
                value_loss_tokens,
                view.response_sample_indices,
                sample_count,
            )
        )
        # Every original response token retains its KL gradient, including
        # tokens excluded from the policy objective. expm1 is stable near 0.
        old_new_kl = torch.expm1(raw_log_ratio) - raw_log_ratio
        if keep is not None:
            clipped_mask = clipped_mask & keep
        kl_trajectory_sum, kl_token_sum, _ = (
            sum_token_values_by_trajectory(
                old_new_kl.float(),
                view.response_sample_indices,
                sample_count,
            )
        )
        critic_loss_sum = (
            value_loss_trajectory_sum if critic_token_scale is None
            else value_loss_token_sum * critic_token_scale
        )
        trajectory_loss_sum = (
            policy_trajectory_sum
            + self.args.value_loss_coef * critic_loss_sum
            + self.args.old_new_kl_coef * kl_trajectory_sum
        )
        loss_inputs = [
            ("old_logprobs", view.old_logprobs),
            ("raw_advantages", raw_advantages),
            ("actor_advantages", actor_advantages),
            ("returns", returns),
            ("ratio", valid_ratio),
            ("value_loss", value_loss_tokens),
            ("old_new_kl", old_new_kl),
            ("loss", trajectory_loss_sum),
        ]
        if token_filter is not None:
            if not torch.stack([torch.isfinite(tensor).all() for _, tensor in loss_inputs]).all():
                token_filter.invalidate()
                return self._zero_ppo_loss(view)
        else:
            _raise_if_nonfinite_tensors(loss_inputs, context="PPO ratio/loss")

        with torch.no_grad():
            values_detached = view.current_values.detach().float()
            returns_float = returns.float()
            raw_advantages64 = raw_advantages.double()
            entropy_sum = values_detached.new_zeros(())
            clipped_count = values_detached.new_zeros(())
            if view.value_logits is not None:
                value_logprobs = F.log_softmax(view.value_logits.float(), dim=-1)
                entropy_sum = -(value_logprobs.exp() * value_logprobs).sum()
                clipped_count = ((returns < self.value_head.v_min) | (returns > self.value_head.v_max)).sum()
            stats = PPOReductionStats(
                policy_trajectory_sum=policy_trajectory_sum,
                value_loss_trajectory_sum=value_loss_trajectory_sum,
                kl_trajectory_sum=kl_trajectory_sum,
                value_loss_token_sum=value_loss_token_sum,
                value_squared_error_sum=squared_error.detach().sum(),
                hl_gauss_entropy_sum=entropy_sum,
                hl_gauss_clipped_count=clipped_count,
                kl_token_sum=kl_token_sum,
                valid_trajectory_count=valid_trajectory_count,
                clip_count=clipped_mask.sum(),
                value_sum=values_detached.sum(),
                return_sum=returns_float.sum(),
                return_sq_sum=returns_float.square().sum(),
                raw_advantage_sum=raw_advantages64.sum(),
                raw_advantage_sq_sum=raw_advantages64.square().sum(),
                raw_advantage_count=raw_advantages64.new_tensor(
                    raw_advantages64.numel()
                ),
                terminated_count=view.terminated.sum(),
                truncated_count=view.truncated.sum(),
                policy_entropy_sum=(
                    view.policy_entropy if view.policy_entropy is not None else values_detached.new_zeros(())
                ),
                policy_entropy_token_count=valid_trajectory_count.new_tensor(
                    view.current_logprobs.numel() if view.policy_entropy is not None else 0
                ),
            ).pack()
        return trajectory_loss_sum, stats

    def _compute_ppo_reduction_sums_unchecked(
        self,
        view: PPOFlatTokenView,
        *,
        ema_mean: float | None = None,
        ema_scale: float | None = None,
        critic_token_scale: float | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Hot-path PPO objective for a CPU-validated packed batch."""
        self._observe_ppo_raw_kl(view)
        if self._ppo_window_should_stop(view):
            return self._zero_ppo_loss(view)
        mode = self.args.ppo_advantage_normalization
        if mode == "optimizer_window":
            raise RuntimeError(
                "Optimizer-window PPO must use frozen two-pass targets."
            )
        raw_advantages, returns = self._compute_ppo_raw_targets_unchecked(view)
        if mode == "none":
            actor_advantages = raw_advantages
        elif mode == "ema_rms":
            if ema_scale is None:
                raise RuntimeError("EMA-RMS PPO requires a frozen EMA scale.")
            actor_advantages = raw_advantages / ema_scale
        elif mode == "ema_zscore":
            if ema_mean is None or ema_scale is None:
                raise RuntimeError(
                    "EMA-ZScore PPO requires frozen EMA mean and scale."
                )
            actor_advantages = (raw_advantages - ema_mean) / ema_scale
        else:
            raise ValueError(
                "Unsupported PPO advantage normalization mode: "
                f"{mode!r}."
            )
        return self._compute_ppo_loss_from_targets_unchecked(
            view,
            raw_advantages=raw_advantages,
            actor_advantages=actor_advantages,
            returns=returns,
            check_early_stop=False,
            critic_token_scale=critic_token_scale,
        )

    def _compute_packed_ppo_reduction_sums(
        self,
        batch: Dict[str, torch.Tensor],
        *,
        max_seqlen: int,
        ema_mean: float | None = None,
        ema_scale: float | None = None,
        critic_token_scale: float | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._compute_ppo_reduction_sums_unchecked(
            self._forward_ppo_token_view(
                batch,
                max_seqlen=max_seqlen,
            ),
            ema_mean=ema_mean,
            ema_scale=ema_scale,
            critic_token_scale=critic_token_scale,
        )

    def _validate_prepared_packed_ppo_batch(
        self,
        prepared: PreparedVarlenPack,
    ) -> None:
        """Validate PPO timeline metadata on CPU before any FSDP forward."""
        batch = prepared.batch
        action_end_mask = batch.get("response_action_ends")
        if getattr(self.args, "pbrs_reward", False) and action_end_mask is None:
            raise ValueError("PBRS PPO packs require action boundaries.")
        target_indices = batch["target_indices"]
        valid_token_count = int(target_indices.numel())
        sample_count = int(batch["response_counts"].numel())
        bootstrap_mask = torch.zeros(sample_count, dtype=torch.bool)
        bootstrap_sample_indices = batch["bootstrap_sample_indices"].long()
        if bootstrap_sample_indices.numel() > 0:
            bootstrap_mask[bootstrap_sample_indices] = True
        zeros = torch.zeros(valid_token_count, dtype=torch.float32)
        bootstrap_values = torch.zeros(sample_count, dtype=torch.float32)
        view = PPOFlatTokenView(
            current_logprobs=zeros,
            old_logprobs=batch["response_logprobs"].float(),
            current_values=zeros,
            rewards=batch["response_rewards"].float(),
            terminated=batch["response_terminated"],
            truncated=batch["response_truncated"],
            response_sample_indices=batch["response_sample_indices"].long(),
            response_ordinals=batch["response_ordinals"].long(),
            response_counts=batch["response_counts"].long(),
            bootstrap_values=bootstrap_values,
            bootstrap_mask=bootstrap_mask,
            action_end_mask=action_end_mask,
        )
        self._validate_ppo_flat_token_view(view)
        self._validate_ppo_boundary_layout(view)
        if getattr(self.args, "ppo_gae_mode", "jit") == "rollout":
            for name in ("raw_advantages", "returns"):
                target = batch.get(name)
                if target is None or target.shape != zeros.shape or not torch.isfinite(target).all():
                    raise ValueError(f"Rollout PPO pack requires finite response-aligned {name}.")

    def _rollout_ppo_optimizer_window_moments(
        self, window: List[PreparedVarlenPack], *, global_valid_token_count: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Read frozen replay advantages; no model prepass or historical EMA."""
        local_moments = torch.zeros(3, dtype=torch.float64)
        for prepared in window:
            advantages = prepared.batch["raw_advantages"].double()
            local_moments[0] += advantages.sum()
            local_moments[1] += advantages.square().sum()
            local_moments[2] += advantages.numel()
        moments = local_moments.to(self.device)
        dist.all_reduce(moments, op=dist.ReduceOp.SUM, group=self.loss_pg)
        return self._finalize_ppo_advantage_moments(
            moments, expected_count=global_valid_token_count,
        )

    def _ppo_prepass_named_buffers(self):
        if self.value_head is None:
            raise RuntimeError("PPO forward requires an initialized Value Head.")
        critic = getattr(self, "critic_backbone", None)
        backbone = ("model", self.model) if critic is None else ("critic_backbone", critic)
        for root_name, root in (backbone, ("value_head", self.value_head)):
            for name, buffer in root.named_buffers():
                yield f"{root_name}.{name}", buffer

    def _snapshot_ppo_forward_buffers(self) -> Dict[str, torch.Tensor]:
        return {
            name: buffer.detach().clone()
            for name, buffer in self._ppo_prepass_named_buffers()
        }

    def _validate_ppo_forward_buffers_unchanged(
        self,
        snapshots: Dict[str, torch.Tensor],
    ) -> None:
        current = dict(self._ppo_prepass_named_buffers())
        if current.keys() != snapshots.keys():
            raise RuntimeError(
                "PPO forward changed the model buffer set; two-pass target "
                "replay does not support mutable forward state."
            )
        changed = [
            name
            for name, before in snapshots.items()
            if not torch.equal(before, current[name])
        ]
        if changed:
            raise RuntimeError(
                "PPO forward mutated persistent model buffers; two-pass "
                "target replay is unsupported. Changed buffers: "
                f"{changed[:8]}"
            )

    def _precompute_ppo_optimizer_window_targets(
        self,
        window: List[PreparedVarlenPack],
        *,
        global_valid_token_count: int,
    ) -> Tuple[
        List[FrozenPPOTargets],
        torch.Tensor,
        torch.Tensor,
    ]:
        """Freeze one optimizer window and compute its cross-rank moments."""
        local_moments = torch.zeros(
            3,
            device=self.device,
            dtype=torch.float64,
        )
        frozen_targets = []
        validate_buffers = not self._ppo_forward_buffers_validated

        for pack_index, prepared in enumerate(window):
            local_error = None
            frozen = None
            batch = None
            try:
                batch = move_batch_to_device(prepared.batch, self.device)
                cpu_rng_state, cuda_rng_state = self._capture_ppo_rng_state(
                    self.device
                )
                buffer_snapshots = (
                    self._snapshot_ppo_forward_buffers()
                    if validate_buffers and pack_index == 0
                    else None
                )
                with torch.no_grad():
                    if getattr(self, "critic_backbone", None) is None:
                        view = self._forward_ppo_token_view(batch, max_seqlen=prepared.max_seqlen)
                    else:
                        model_kwargs = self._ppo_packed_forward_kwargs(batch, prepared.max_seqlen)
                        view = self._forward_separate_critic(batch, model_kwargs)
                    raw_advantages, returns = (
                        self._compute_ppo_raw_targets_unchecked(view)
                    )
                    _raise_if_nonfinite_tensors(
                        [
                            ("raw_advantages", raw_advantages),
                            ("returns", returns),
                        ],
                        context="PPO target prepass",
                    )
                if buffer_snapshots is not None:
                    self._validate_ppo_forward_buffers_unchanged(
                        buffer_snapshots
                    )
                frozen = self._freeze_ppo_targets(
                    raw_advantages,
                    returns,
                    cpu_rng_state=cpu_rng_state,
                    cuda_rng_state=cuda_rng_state,
                )
                advantages64 = raw_advantages.double()
                local_moments[0] += advantages64.sum()
                local_moments[1] += advantages64.square().sum()
                local_moments[2] += advantages64.numel()
            except Exception as exc:
                local_error = repr(exc)
                print(
                    f"[rank {self.rank}] PPO target prepass failed at "
                    f"pack {pack_index}: {local_error}"
                )
            finally:
                del batch

            success = torch.tensor(
                0 if local_error is not None else 1,
                device=self.device,
                dtype=torch.int32,
            )
            dist.all_reduce(
                success,
                op=dist.ReduceOp.MIN,
                group=self.loss_pg,
            )
            if int(success.item()) != 1:
                raise RuntimeError(
                    "At least one FSDP rank failed during PPO target "
                    f"prepass pack {pack_index}; see rank logs."
                )
            assert frozen is not None
            frozen_targets.append(frozen)

        self._ppo_forward_buffers_validated = True
        dist.all_reduce(
            local_moments,
            op=dist.ReduceOp.SUM,
            group=self.loss_pg,
        )
        advantage_mean, advantage_std = (
            self._finalize_ppo_advantage_moments(
                local_moments,
                expected_count=global_valid_token_count,
            )
        )
        return (
            frozen_targets,
            advantage_mean,
            advantage_std,
        )

    def _prepare_fixed_episode_window(
        self, trainer_optimizer_step: int,
    ) -> List[PreparedVarlenPack]:
        """Pack an exact episode quota and align nonempty packs across ranks."""
        samples = None
        indices = None
        local_error = None
        try:
            samples = self._sample_fixed_episode_batch()
            indices = pack_sequence_indices(
                [len(sample.input_ids) for sample in samples],
                token_budget=self.args.train_token_budget,
                max_sequences=self.args.train_max_sequences_per_pack,
            )
        except Exception as exc:
            local_error = repr(exc)
            print(f"[rank {self.rank}] Fixed episode sampling/packing failed: {local_error}")

        # No rank may enter the pack-count collective if a peer failed while
        # sampling/packing. The enclosing window also coordinates collation
        # errors after the MAX collective.
        success = torch.tensor(int(local_error is None), device=self.device, dtype=torch.int32)
        dist.all_reduce(success, op=dist.ReduceOp.MIN, group=self.loss_pg)
        if int(success.item()) != 1:
            raise RuntimeError("A rank failed to sample/pack its fixed episode quota; see per-rank logs.")
        assert samples is not None and indices is not None
        pack_count = torch.tensor(len(indices), device=self.device, dtype=torch.int64)
        dist.all_reduce(pack_count, op=dist.ReduceOp.MAX, group=self.loss_pg)
        indices = split_packs_to_count(
            indices, int(pack_count.item()), [len(sample.input_ids) for sample in samples],
        )
        # Equal per-rank episode quotas guarantee every rank can split up to
        # the maximum pack count, without dummy samples or duplicate losses.
        return [
            self._make_prepared_varlen_pack([samples[index] for index in pack], trainer_optimizer_step)
            for pack in indices
        ]

    def _prepare_varlen_optimizer_window(
        self,
        trainer_optimizer_step: int,
    ) -> List[PreparedVarlenPack]:
        """Prepare a CPU optimizer window and synchronize preparation errors."""
        window = None
        local_error = None
        try:
            if getattr(self.args, "global_batch_size", None) is not None:
                window = self._prepare_fixed_episode_window(trainer_optimizer_step)
            else:
                window = [
                    self._next_varlen_cpu_pack(trainer_optimizer_step)
                    for _ in range(self.args.grad_accum_steps)
                ]
            if self.args.rl_algorithm == "ppo":
                for prepared in window:
                    self._validate_prepared_packed_ppo_batch(prepared)
        except Exception as exc:
            local_error = repr(exc)
            print(
                f"[rank {self.rank}] Varlen window preparation failed: "
                f"{local_error}"
            )

        success = torch.tensor(
            0 if local_error is not None else 1,
            device=self.device,
            dtype=torch.int32,
        )
        dist.all_reduce(
            success,
            op=dist.ReduceOp.MIN,
            group=self.loss_pg,
        )
        if int(success.item()) != 1:
            raise RuntimeError(
                "At least one FSDP rank failed to prepare its Varlen "
                "optimizer window; see per-rank logs for the original error."
            )
        assert window is not None
        if self.research is not None:
            self.research.emit("training_window_ready", optimizer_step=self.optimizer_step + 1,
                               train_window_step=getattr(self, "train_window_step", 0) + 1,
                               samples=[item for pack in window for item in pack.telemetry_samples])
        return window

    def _reduce_varlen_window_counts(
        self,
        window: List[PreparedVarlenPack],
    ) -> Tuple[int, int, Dict[str, float]]:
        """Reduce valid counts and packed-token utilization in one collective."""
        global_counts = torch.tensor(
            [
                sum(pack.valid_token_count for pack in window),
                sum(pack.valid_trajectory_count for pack in window),
                sum(pack.total_token_count for pack in window),
            ],
            device=self.device,
            dtype=torch.int64,
        )
        dist.all_reduce(
            global_counts,
            op=dist.ReduceOp.SUM,
            group=self.loss_pg,
        )
        valid_tokens, valid_trajectories, packed_tokens = (
            int(value) for value in global_counts.tolist()
        )
        expected_trajectories = getattr(self.args, "global_batch_size", None)
        if expected_trajectories is not None and valid_trajectories != expected_trajectories:
            raise RuntimeError(
                "Fixed episode batch size mismatch: "
                f"expected={expected_trajectories} actual={valid_trajectories}"
            )
        return (
            valid_tokens,
            valid_trajectories,
            {
                "global_pack_token_count": float(packed_tokens),
                "global_pack_count": float(len(window) * self.fsdp_world_size),
            },
        )

    def _run_ppo_optimizer_step(
        self,
        trainer_optimizer_step: int,
    ) -> Dict[str, object]:
        """Run one attempt; never leak a guard into a target prepass/window."""
        threshold = getattr(self.args, "early_stop_kl", 0.0)
        token_level_filter = getattr(self.args, "token_level_filter", False)
        guard = K2EarlyStopState(threshold) if threshold > 0 and not token_level_filter else None
        self._ppo_early_stop_state = None
        self._ppo_token_filter_state = None
        self._ppo_raw_kl_state = None
        try:
            return self._run_ppo_optimizer_window(trainer_optimizer_step, guard)
        finally:
            self._ppo_early_stop_state = None
            self._ppo_token_filter_state = None
            self._ppo_raw_kl_state = None

    def _critic_uses_token_reduction(self) -> bool:
        return (
            bool(getattr(self.args, "hl_gauss_num_bins", 0))
            and getattr(self.args, "critic_loss_reduction", "token_equal") == "token_equal"
        )

    def _run_ppo_optimizer_window(
        self, trainer_optimizer_step: int, guard: K2EarlyStopState | None,
    ) -> Dict[str, object]:
        """Run one globally trajectory-normalized packed PPO optimizer step."""
        window = self._prepare_varlen_optimizer_window(trainer_optimizer_step)
        (
            global_valid_token_count,
            global_valid_trajectory_count,
            pack_stats,
        ) = self._reduce_varlen_window_counts(window)
        if global_valid_token_count <= 0:
            raise RuntimeError(
                "Global packed PPO optimizer window contains no valid "
                "response tokens."
            )
        if global_valid_trajectory_count <= 0:
            raise RuntimeError(
                "Global packed PPO optimizer window contains no valid "
                "trajectories."
            )

        critic_token_equal = self._critic_uses_token_reduction()
        # The final backward divides by the global trajectory count. This
        # rescales the critic numerator to use the global token count instead.
        loss_kwargs = (
            {"critic_token_scale": global_valid_trajectory_count / global_valid_token_count}
            if critic_token_equal else {}
        )
        rollout_gae = getattr(self.args, "ppo_gae_mode", "jit") == "rollout"
        normalization_mode = self.args.ppo_advantage_normalization
        ema_mode = normalization_mode in ("ema_rms", "ema_zscore")
        if rollout_gae and normalization_mode != "optimizer_window":
            raise ValueError("Rollout GAE requires optimizer_window normalization.")
        ema_mean = None if rollout_gae else self.ppo_adv_ema_mean
        ema_variance = None if rollout_gae else self.ppo_adv_ema_variance
        if (ema_mean is None) != (ema_variance is None):
            raise RuntimeError(
                "PPO advantage EMA mean and variance must be initialized "
                "together."
            )
        ema_initialized = ema_mean is not None
        use_optimizer_window = (
            normalization_mode == "optimizer_window"
            or (ema_mode and not ema_initialized)
        )
        ema_scale = None
        if ema_mode and ema_initialized:
            assert ema_mean is not None
            assert ema_variance is not None
            if not math.isfinite(ema_mean) or not math.isfinite(ema_variance):
                raise RuntimeError("PPO advantage EMA state must be finite.")
            if ema_variance < 0.0:
                raise RuntimeError("PPO advantage EMA variance must be >= 0.")
            if normalization_mode == "ema_rms":
                raw_ema_scale = math.sqrt(
                    max(ema_variance + ema_mean * ema_mean, 0.0)
                )
            else:
                raw_ema_scale = math.sqrt(max(ema_variance, 0.0))
            ema_scale = max(
                raw_ema_scale,
                self.args.ppo_advantage_min_scale,
            )

        frozen_window = None
        advantage_mean = None
        advantage_std = None
        if rollout_gae:
            advantage_mean, advantage_std = self._rollout_ppo_optimizer_window_moments(
                window, global_valid_token_count=global_valid_token_count,
            )
        elif use_optimizer_window:
            (
                frozen_window,
                advantage_mean,
                advantage_std,
            ) = self._precompute_ppo_optimizer_window_targets(
                window,
                global_valid_token_count=global_valid_token_count,
            )

        # Target prepasses do not backpropagate or consume guard observations.
        # Exactly one observation is made for each actual training pack.
        self._ppo_early_stop_state = guard
        token_filter = (
            K2TokenFilterState(getattr(self.args, "token_filter_kl_threshold", 0.01))
            if getattr(self.args, "token_level_filter", False) else None
        )
        self._ppo_token_filter_state = token_filter
        raw_kl_monitor = RawTokenKLState()
        self._ppo_raw_kl_state = raw_kl_monitor
        local_reduction_stats = PPOReductionStats.zeros(self.device)
        local_version_stats = torch.zeros(
            2,
            device=self.device,
            dtype=torch.float64,
        )
        for pack_index, prepared in enumerate(window):
            batch = move_batch_to_device(prepared.batch, self.device)
            if rollout_gae or frozen_window is not None:
                replay_kwargs = {}
                if frozen_window is not None:
                    frozen = frozen_window[pack_index]
                    if getattr(self, "critic_backbone", None) is None:
                        self._restore_ppo_rng_state(
                            self.device, frozen.cpu_rng_state, frozen.cuda_rng_state,
                        )
                    else:
                        replay_kwargs["frozen_critic_rng"] = frozen
                view = self._forward_ppo_token_view(
                    batch, max_seqlen=prepared.max_seqlen, **replay_kwargs,
                )
                if rollout_gae:
                    raw_advantages = batch["raw_advantages"]
                    returns = batch["returns"]
                else:
                    self._validate_frozen_ppo_targets(view, frozen)
                    raw_advantages = frozen.raw_advantages.to(
                        device=self.device, dtype=torch.float32,
                    )
                    returns = frozen.returns.to(
                        device=self.device, dtype=torch.float32,
                    )
                assert advantage_mean is not None
                assert advantage_std is not None
                actor_advantages = self._normalize_ppo_advantages(
                    raw_advantages,
                    mean=advantage_mean,
                    std=advantage_std,
                    eps=self.args.ppo_adv_norm_eps,
                )
                trajectory_loss_sum, reduction_stats = (
                    self._compute_ppo_loss_from_targets_unchecked(
                        view,
                        raw_advantages=raw_advantages,
                        actor_advantages=actor_advantages,
                        returns=returns,
                        **loss_kwargs,
                    )
                )
            else:
                trajectory_loss_sum, reduction_stats = (
                    self._compute_packed_ppo_reduction_sums(
                        batch,
                        max_seqlen=prepared.max_seqlen,
                        ema_mean=ema_mean,
                        ema_scale=ema_scale,
                        **loss_kwargs,
                    )
                )
            backward_loss = (
                trajectory_loss_sum
                / float(global_valid_trajectory_count)
            )
            backward_loss.backward()
            local_reduction_stats.add_(reduction_stats)
            local_version_stats[0] += prepared.version_lag_sum
            local_version_stats[1] += prepared.sample_count
            self.train_micro_step += 1
            del batch, trajectory_loss_sum, reduction_stats, backward_loss
            if rollout_gae or frozen_window is not None:
                del view, raw_advantages, actor_advantages, returns
                if frozen_window is not None:
                    del frozen

        dist.all_reduce(
            local_reduction_stats,
            op=dist.ReduceOp.SUM,
            group=self.loss_pg,
        )
        dist.all_reduce(
            local_version_stats,
            op=dist.ReduceOp.SUM,
            group=self.loss_pg,
        )

        stats = PPOReductionStats.unpack(
            local_reduction_stats
        ).to_float_dict()
        filter_metrics = token_filter.finalize(group=self.loss_pg) if token_filter is not None else {}
        raw_kl_metrics = raw_kl_monitor.finalize(group=self.loss_pg)
        if raw_kl_metrics["raw_kl_token_count"] != global_valid_token_count:
            raise RuntimeError(
                "Raw PPO KL response-token count does not match the optimizer window: "
                f"{raw_kl_metrics['raw_kl_token_count']} != {global_valid_token_count}."
            )
        token_filter_discard = token_filter is not None and (
            token_filter.nonfinite_tokens > 0 or token_filter.invalid_microbatches > 0
            or (
                token_filter.kept_tokens == 0
                and self.args.value_loss_coef == 0
                and self.args.old_new_kl_coef == 0
            )
        )
        monitoring_metrics = {
            **(guard.metrics() if guard is not None else {}),
            **filter_metrics,
            **raw_kl_metrics,
            "k2_kl": raw_kl_metrics["raw_k2_kl"],
            "k3_kl": raw_kl_metrics["raw_k3_kl"],
        }
        if token_filter is not None:
            monitoring_metrics["early_stop"] = 0.0
        if (guard is not None and guard.stop_ppo) or token_filter_discard:
            # Zero backward does not erase gradients accumulated before the
            # trigger. Clear the whole window and never enter AdamW/LR/EMA.
            self.optimizer.zero_grad(set_to_none=True)
            ep_metrics = self._reduce_ep_dispatch_metrics()
            if self.research is not None:
                self.research.emit("optimizer_discarded", optimizer_step=self.optimizer_step,
                    train_window_step=getattr(self, "train_window_step", 0) + 1,
                    response_tokens=sum(pack.valid_token_count for pack in window),
                    trajectories=sum(pack.valid_trajectory_count for pack in window),
                    **monitoring_metrics)
            if self.rank == 0:
                reason = (
                    f"K2_max_microbatch={guard.max_microbatch_kl:.6g} threshold={guard.threshold:.6g}"
                    if guard is not None else
                    f"token_filter kept={token_filter.kept_tokens} "
                    f"nonfinite={token_filter.nonfinite_tokens} invalid={token_filter.invalid_microbatches}"
                )
                print(f"[train] Discarded PPO window: {reason}; optimizer/LR/EMA unchanged.")
            return {
                **pack_stats, **ep_metrics, **monitoring_metrics,
                "optimizer_step_skipped": 1.0,
                "global_ppo_stats": {name: 0.0 for name in PPOReductionStats.names()},
                "global_valid_token_count": float(global_valid_token_count),
                "global_valid_trajectory_count": float(global_valid_trajectory_count),
                "global_version_lag_sum": float(local_version_stats[0].item()),
                "global_sample_count": float(local_version_stats[1].item()),
                "value_loss_mean": 0.0, "loss_mean": 0.0,
                "kl_trajectory_mean": 0.0, "kl_token_mean": 0.0, "clip_fraction": 0.0,
                "current_lr": self.optimizer.param_groups[0]["lr"],
            }
        stats_valid_trajectory_count = int(
            stats["valid_trajectory_count"]
        )
        if stats_valid_trajectory_count != global_valid_trajectory_count:
            raise RuntimeError(
                "Prepared and forward PPO valid-trajectory counts differ: "
                f"{global_valid_trajectory_count} != "
                f"{stats_valid_trajectory_count}."
            )
        raw_advantage_count = stats["raw_advantage_count"]
        if raw_advantage_count != float(global_valid_token_count):
            raise RuntimeError(
                "Global raw advantage count does not match global valid-token "
                f"count: {raw_advantage_count} != "
                f"{global_valid_token_count}."
            )
        raw_advantage_mean = (
            stats["raw_advantage_sum"] / raw_advantage_count
        )
        raw_advantage_variance = max(
            stats["raw_advantage_sq_sum"] / raw_advantage_count
            - raw_advantage_mean * raw_advantage_mean,
            0.0,
        )
        if not math.isfinite(raw_advantage_mean) or not math.isfinite(
            raw_advantage_variance
        ):
            raise RuntimeError(
                "Global PPO raw advantage moments must be finite."
            )

        candidate_ema_mean = None
        candidate_ema_variance = None
        if ema_mode:
            if not ema_initialized:
                candidate_ema_mean = raw_advantage_mean
                candidate_ema_variance = raw_advantage_variance
            else:
                assert ema_mean is not None
                assert ema_variance is not None
                alpha = 1.0 - self.args.ppo_advantage_ema_beta
                delta = raw_advantage_mean - ema_mean
                candidate_ema_mean = (
                    self.args.ppo_advantage_ema_beta * ema_mean
                    + alpha * raw_advantage_mean
                )
                candidate_ema_variance = max(
                    self.args.ppo_advantage_ema_beta * ema_variance
                    + alpha * raw_advantage_variance
                    + self.args.ppo_advantage_ema_beta
                    * alpha
                    * delta
                    * delta,
                    0.0,
                )
            if not math.isfinite(candidate_ema_mean) or not math.isfinite(
                candidate_ema_variance
            ):
                raise RuntimeError(
                    "Updated PPO advantage EMA moments must be finite."
                )

        ep_metrics = self._reduce_ep_dispatch_metrics()
        current_lr = self._finalize_optimizer_step()
        if self.research is not None:
            self.research.emit("optimizer_committed", optimizer_step=self.optimizer_step,
                               train_window_step=getattr(self, "train_window_step", 0) + 1,
                               response_tokens=sum(pack.valid_token_count for pack in window),
                               trajectories=sum(pack.valid_trajectory_count for pack in window),
                               samples=[item for pack in window for item in pack.telemetry_samples])
        if ema_mode:
            assert candidate_ema_mean is not None
            assert candidate_ema_variance is not None
            self.ppo_adv_ema_mean = candidate_ema_mean
            self.ppo_adv_ema_variance = candidate_ema_variance

        token_count = float(global_valid_token_count)
        trajectory_count = float(global_valid_trajectory_count)
        policy_loss_mean = (
            stats["policy_trajectory_sum"] / trajectory_count
        )
        value_loss_mean = (
            stats["value_loss_token_sum"] / token_count if critic_token_equal
            else stats["value_loss_trajectory_sum"] / trajectory_count
        )
        kl_trajectory_mean = (
            stats["kl_trajectory_sum"] / trajectory_count
        )
        kl_token_mean = stats["kl_token_sum"] / token_count
        global_version_lag_sum, global_sample_count = (
            local_version_stats.tolist()
        )
        return {
            **pack_stats,
            **ep_metrics,
            **monitoring_metrics,
            "optimizer_step_skipped": 0.0,
            "global_ppo_stats": stats,
            "global_valid_token_count": token_count,
            "global_valid_trajectory_count": trajectory_count,
            "global_version_lag_sum": global_version_lag_sum,
            "global_sample_count": global_sample_count,
            "value_loss_mean": value_loss_mean,
            "loss_mean": (
                policy_loss_mean
                + self.args.value_loss_coef * value_loss_mean
                + self.args.old_new_kl_coef * kl_trajectory_mean
            ),
            "kl_trajectory_mean": kl_trajectory_mean,
            "kl_token_mean": kl_token_mean,
            "clip_fraction": stats["clip_count"] / token_count,
            "current_lr": current_lr,
        }

    def _run_grpo_optimizer_step(
        self,
        trainer_optimizer_step: int,
    ) -> Dict[str, float]:
        """Run one globally trajectory-normalized packed GRPO step."""
        window = self._prepare_varlen_optimizer_window(trainer_optimizer_step)
        (
            global_valid_token_count,
            global_valid_trajectory_count,
            pack_stats,
        ) = self._reduce_varlen_window_counts(window)
        if global_valid_token_count <= 0:
            raise RuntimeError(
                "Global Varlen optimizer window contains no valid "
                "response tokens."
            )
        if global_valid_trajectory_count <= 0:
            raise RuntimeError(
                "Global GRPO optimizer window contains no valid "
                "trajectories."
            )

        local_reduction_stats = GRPOReductionStats.zeros(self.device)
        local_version_stats = torch.zeros(
            2,
            device=self.device,
            dtype=torch.float64,
        )
        for prepared_pack in window:
            batch = move_batch_to_device(prepared_pack.batch, self.device)
            trajectory_loss_sum, loss_stats = self._compute_rl_loss(
                batch,
                max_seqlen=prepared_pack.max_seqlen,
            )
            backward_loss = (
                trajectory_loss_sum
                / float(global_valid_trajectory_count)
            )
            backward_loss.backward()

            reduction_stats = loss_stats["reduction_stats"]
            local_reduction_stats.add_(reduction_stats)
            local_version_stats[0] += prepared_pack.version_lag_sum
            local_version_stats[1] += prepared_pack.sample_count
            self.train_micro_step += 1
            del batch, trajectory_loss_sum, backward_loss, reduction_stats

        dist.all_reduce(
            local_reduction_stats,
            op=dist.ReduceOp.SUM,
            group=self.loss_pg,
        )
        dist.all_reduce(
            local_version_stats,
            op=dist.ReduceOp.SUM,
            group=self.loss_pg,
        )
        reduced_stats = (
            GRPOReductionStats.unpack(
                local_reduction_stats
            ).to_float_dict()
        )
        global_policy_trajectory_sum = reduced_stats[
            "policy_trajectory_sum"
        ]
        global_kl_trajectory_sum = reduced_stats[
            "old_new_kl_k3_trajectory_sum"
        ]
        global_kl_token_sum = reduced_stats["old_new_kl_k3_token_sum"]
        global_clip_count = reduced_stats["ppo_clip_count"]
        stats_valid_trajectory_count = int(
            reduced_stats["valid_trajectory_count"]
        )
        if stats_valid_trajectory_count != global_valid_trajectory_count:
            raise RuntimeError(
                "Prepared and forward GRPO valid-trajectory counts differ: "
                f"{global_valid_trajectory_count} != "
                f"{stats_valid_trajectory_count}."
            )
        global_version_lag_sum, global_sample_count = local_version_stats.tolist()

        ep_metrics = self._reduce_ep_dispatch_metrics()
        current_lr = self._finalize_optimizer_step()

        token_count = float(global_valid_token_count)
        trajectory_count = float(global_valid_trajectory_count)
        policy_loss_trajectory_mean = (
            global_policy_trajectory_sum / trajectory_count
        )
        kl_trajectory_mean = global_kl_trajectory_sum / trajectory_count
        kl_token_mean = global_kl_token_sum / token_count

        return {
            **pack_stats,
            **ep_metrics,
            "policy_trajectory_metric_sum": global_policy_trajectory_sum,
            "kl_trajectory_metric_sum": global_kl_trajectory_sum,
            "kl_token_metric_sum": global_kl_token_sum,
            "clip_metric_sum": global_clip_count,
            "trajectory_metric_weight": trajectory_count,
            "token_metric_weight": token_count,
            "global_valid_token_count": token_count,
            "global_valid_trajectory_count": trajectory_count,
            "global_version_lag_sum": global_version_lag_sum,
            "global_sample_count": global_sample_count,
            "loss_mean": (
                policy_loss_trajectory_mean
                + self.args.old_new_kl_coef * kl_trajectory_mean
            ),
            "kl_trajectory_mean": kl_trajectory_mean,
            "kl_token_mean": kl_token_mean,
            "clip_fraction": global_clip_count / token_count,
            "current_lr": current_lr,
        }

    def train_until_next_sync(
        self,
        num_optimizer_steps: int = 100,
        trainer_version: int | None = None,
    ) -> Dict[str, float]:
        """Attempt at most one bounded segment; count only committed updates."""
        if num_optimizer_steps < 1:
            raise ValueError("num_optimizer_steps must be >= 1")
        start_optimizer_step = self.optimizer_step
        self.train_window_step = getattr(self, "train_window_step", 0)
        start_window_step = self.train_window_step
        # The caller has already published these weights. Callers that omit the
        # version publish once before each segment, starting at version zero.
        if trainer_version is None:
            trainer_version = len(self.published_optimizer_steps)
        self.published_optimizer_steps.setdefault(trainer_version, start_optimizer_step)
        stop_after_steps = getattr(self.args, "stop_after_steps", 0)
        target_optimizer_step = min(
            self.optimizer_step + num_optimizer_steps,
            self.args.max_steps,
            stop_after_steps if stop_after_steps > 0 else self.args.max_steps,
        )
        global_steps = []
        aggregate_ppo_stats = {
            name: 0.0 for name in PPOReductionStats.names()
        }
        for _ in range(num_optimizer_steps):
            if self.optimizer_step >= target_optimizer_step:
                break
            if self.args.rl_algorithm == "ppo":
                step_stats = self._run_ppo_optimizer_step(self.optimizer_step)
            else:
                step_stats = self._run_grpo_optimizer_step(self.optimizer_step)
            self.train_window_step += 1
            if getattr(self.args, "separate_critic_backbone", False) and self.train_window_step <= 3:
                print(
                    f"[train] rank={self.rank} window={self.train_window_step} "
                    f"peak_allocated={torch.cuda.max_memory_allocated(self.device) / 1024**3:.2f}GiB "
                    f"peak_reserved={torch.cuda.max_memory_reserved(self.device) / 1024**3:.2f}GiB"
                )
            skipped = bool(step_stats.get("optimizer_step_skipped", False))
            if self.args.rl_algorithm == "ppo" and not skipped:
                for name, value in step_stats["global_ppo_stats"].items():
                    aggregate_ppo_stats[name] += value
            global_steps.append(step_stats)
            if self.rank == 0 and os.environ.get("TW_EVENT_DIR"):
                from framework_benchmark.events import emit
                emit({"kind": "optimizer_discard" if skipped else "optimizer_commit", "episode_id": "optimizer",
                      "optimizer_step": self.optimizer_step,
                      "train_window_step": self.train_window_step,
                      "response_token_uses": int(step_stats["global_valid_token_count"]),
                      "metrics": step_stats})
            if (
                self.rank == 0
                and self.optimizer_step % self.args.log_every == 0
            ):
                value_text = (
                    f" value={step_stats['value_loss_mean']:.6f}"
                    if self.args.rl_algorithm == "ppo"
                    else ""
                )
                trajectory_kl_text = (
                    " kl_trajectory_mean="
                    f"{step_stats['kl_trajectory_mean']:.6f}"
                )
                ep_text = (
                    " ep_load_max_mean="
                    f"{step_stats['ep_last_forward_load_max_over_mean']:.3f}"
                    " ep_recv_max_mean="
                    f"{step_stats['ep_last_forward_recv_max_over_mean']:.3f}"
                    if self.expert_parallel_setup is not None
                    else ""
                )
                token_filter_text = (
                    f" token_filter_kept={step_stats['token_filter/kept_tokens']:.0f}"
                    f" token_filter_masked_fraction={step_stats['token_filter/masked_fraction']:.4f}"
                    if "token_filter/kept_tokens" in step_stats else ""
                )
                raw_kl_text = (
                    f" raw_k2_kl={step_stats['raw_k2_kl']:.6g}"
                    f" raw_k3_kl={step_stats['raw_k3_kl']:.6g}"
                    if "raw_k2_kl" in step_stats else ""
                )
                print(
                    "[train] "
                    f"train_window_step={self.train_window_step} "
                    f"optimizer_step={self.optimizer_step} "
                    f"early_stop={int(step_stats.get('early_stop', 0))} "
                    f"optimizer_step_skipped={int(skipped)} "
                    f"loss={step_stats['loss_mean']:.6f}"
                    f"{value_text} "
                    f"{trajectory_kl_text} "
                    f"kl_token_mean={step_stats['kl_token_mean']:.6f} "
                    f"clip_frac={step_stats['clip_fraction']:.4f} "
                    f"tokens={step_stats['global_valid_token_count']:.0f} "
                    f"episode_uses={step_stats['global_valid_trajectory_count']:.0f} "
                    f"microbatches_per_rank={step_stats['global_pack_count'] / self.fsdp_world_size:.0f} "
                    f"lr={step_stats['current_lr']:.8g}"
                    f"{token_filter_text}"
                    f"{raw_kl_text}"
                    f"{ep_text}"
                )

        valid_tokens = sum(
            float(step["global_valid_token_count"])
            for step in global_steps
        )
        committed_steps = [step for step in global_steps if not step.get("optimizer_step_skipped", False)]
        version_lag_mean = sum(
            float(step["global_version_lag_sum"]) / float(step["global_sample_count"])
            for step in committed_steps
        ) / max(len(committed_steps), 1)
        result = {
            "rank": self.rank,
            "train_windows_run": self.train_window_step - start_window_step,
            "train_window_step": self.train_window_step,
            "skipped_windows": sum(bool(step.get("optimizer_step_skipped", False)) for step in global_steps),
            "optimizer_steps_run": self.optimizer_step - start_optimizer_step,
            "optimizer_step": self.optimizer_step,
            "reached_max_steps": self.optimizer_step >= self.args.max_steps,
            "reached_stop_after_steps": (
                stop_after_steps > 0 and self.optimizer_step >= stop_after_steps
            ),
            "segment_valid_tokens": valid_tokens,
            "segment_version_lag_mean": version_lag_mean,
            "learning_rate": self.optimizer.param_groups[0]["lr"],
        }
        k2_tokens = sum(float(step["global_valid_token_count"]) for step in global_steps if "k2_kl" in step)
        result["segment_k2_kl"] = (
            sum(float(step["k2_kl"]) * float(step["global_valid_token_count"])
                for step in global_steps if "k2_kl" in step) / k2_tokens
            if k2_tokens else 0.0
        )
        raw_kl_steps = [step for step in global_steps if "raw_kl_token_count" in step]
        raw_kl_tokens = sum(float(step["raw_kl_token_count"]) for step in raw_kl_steps)
        result["segment_raw_kl_token_count"] = raw_kl_tokens
        result["segment_raw_kl_nonfinite_tokens"] = sum(
            int(step["raw_kl_nonfinite_tokens"]) for step in raw_kl_steps
        )
        result["segment_k3_kl"] = 0.0
        if raw_kl_steps:
            # Include rejected windows and weight both estimators by exactly
            # the same original token counts, never by packs or trajectories.
            for estimator in ("k2", "k3"):
                result[f"segment_{estimator}_kl"] = sum(
                    float(step[f"raw_{estimator}_kl"]) * float(step["raw_kl_token_count"])
                    for step in raw_kl_steps
                ) / max(raw_kl_tokens, 1.0)
        result["segment_k2_kl_max_microbatch"] = max(
            (float(step.get("k2_kl_max_microbatch", 0.0)) for step in global_steps), default=0.0,
        )
        result["segment_early_stop_fraction"] = sum(
            bool(step.get("early_stop", step.get("optimizer_step_skipped", False)))
            for step in global_steps
        ) / max(len(global_steps), 1)
        token_filter_steps = [step for step in global_steps if "token_filter/action_tokens" in step]
        if token_filter_steps:
            prefix = "token_filter/"
            for name in ("action_tokens", "kept_tokens", "masked_tokens", "nonfinite_tokens", "invalid_microbatches"):
                result[prefix + name] = sum(float(step[prefix + name]) for step in token_filter_steps)
            result[prefix + "masked_fraction"] = result[prefix + "masked_tokens"] / max(result[prefix + "action_tokens"], 1)
            result[prefix + "k2_kl"] = result["segment_k2_kl"]
            result[prefix + "kept_k2_kl"] = (
                sum(float(step[prefix + "kept_k2_kl"]) * float(step[prefix + "kept_tokens"])
                    for step in token_filter_steps)
                / max(result[prefix + "kept_tokens"], 1)
            )
            result[prefix + "threshold"] = token_filter_steps[0][prefix + "threshold"]
        pack_token_count = sum(
            float(step["global_pack_token_count"])
            for step in global_steps
        )
        pack_count = sum(
            float(step["global_pack_count"])
            for step in global_steps
        )
        pack_capacity = pack_count * float(self.args.train_token_budget)
        result["segment_episode_uses_per_update"] = (
            sum(float(step["global_valid_trajectory_count"]) for step in global_steps)
            / max(len(global_steps), 1)
        )
        result["segment_microbatches_per_rank_mean"] = (
            pack_count / (self.fsdp_world_size * max(len(global_steps), 1))
        )
        result["segment_input_token_uses_per_update"] = pack_token_count / max(len(global_steps), 1)
        result["segment_pack_token_utilization"] = (
            pack_token_count / pack_capacity
            if pack_capacity > 0
            else 0.0
        )
        if self.expert_parallel_setup is not None:
            step_count = max(len(global_steps), 1)
            result.update(
                {
                    "segment_ep_assignment_count": sum(
                        float(step["ep_last_forward_assignment_count"])
                        for step in global_steps
                    ),
                    "segment_ep_load_max_over_mean": sum(
                        float(step["ep_last_forward_load_max_over_mean"])
                        for step in global_steps
                    ) / step_count,
                    "segment_ep_recv_max_over_mean": sum(
                        float(step["ep_last_forward_recv_max_over_mean"])
                        for step in global_steps
                    ) / step_count,
                    "segment_ep_zero_expert_fraction": sum(
                        float(step["ep_last_forward_zero_expert_fraction"])
                        for step in global_steps
                    ) / step_count,
                }
            )

        if self.args.rl_algorithm == "grpo":
            trajectory_metric_weight = sum(
                float(step["trajectory_metric_weight"])
                for step in global_steps
            )
            token_metric_weight = sum(
                float(step["token_metric_weight"])
                for step in global_steps
            )
            policy_trajectory_metric_sum = sum(
                float(step["policy_trajectory_metric_sum"])
                for step in global_steps
            )
            kl_trajectory_metric_sum = sum(
                float(step["kl_trajectory_metric_sum"])
                for step in global_steps
            )
            kl_token_metric_sum = sum(
                float(step["kl_token_metric_sum"])
                for step in global_steps
            )
            clip_metric_sum = sum(
                float(step["clip_metric_sum"]) for step in global_steps
            )
            trajectory_denominator = max(trajectory_metric_weight, 1.0)
            token_denominator = max(token_metric_weight, 1.0)
            policy_mean = (
                policy_trajectory_metric_sum / trajectory_denominator
            )
            kl_trajectory_mean = (
                kl_trajectory_metric_sum / trajectory_denominator
            )
            kl_token_mean = kl_token_metric_sum / token_denominator
            result.update(
                {
                    "segment_loss_mean": (
                        policy_mean
                        + self.args.old_new_kl_coef * kl_trajectory_mean
                    ),
                    "segment_policy_loss_mean": policy_mean,
                    "segment_value_loss_mean": 0.0,
                    "segment_kl_trajectory_mean": kl_trajectory_mean,
                    "segment_kl_token_mean": kl_token_mean,
                    "segment_clip_frac": (
                        clip_metric_sum / token_denominator
                    ),
                }
            )
            dist.barrier()
            return result

        # Consumed samples/packs above include rejected windows for honest
        # throughput accounting. Loss/value moments use committed data only.
        token_denominator = max(sum(float(step["global_valid_token_count"]) for step in committed_steps), 1.0)
        valid_trajectories = sum(
            float(step["global_valid_trajectory_count"])
            for step in committed_steps
        )
        trajectory_denominator = max(valid_trajectories, 1.0)
        policy_mean = (
            aggregate_ppo_stats["policy_trajectory_sum"]
            / trajectory_denominator
        )
        value_loss_mean = (
            aggregate_ppo_stats["value_loss_trajectory_sum"]
            / trajectory_denominator
        )
        kl_trajectory_mean = (
            aggregate_ppo_stats["kl_trajectory_sum"]
            / trajectory_denominator
        )
        value_loss_token_mean = (
            aggregate_ppo_stats["value_loss_token_sum"]
            / token_denominator
        )
        if self._critic_uses_token_reduction():
            value_loss_mean = value_loss_token_mean
        value_mse_mean = 2.0 * value_loss_token_mean
        if getattr(self.args, "hl_gauss_num_bins", 0):
            value_mse_mean = aggregate_ppo_stats["value_squared_error_sum"] / token_denominator
            result.update(
                segment_value_mse_mean=value_mse_mean,
                hl_gauss_entropy=aggregate_ppo_stats["hl_gauss_entropy_sum"] / token_denominator,
                hl_gauss_clip_fraction=aggregate_ppo_stats["hl_gauss_clipped_count"] / token_denominator,
            )
        kl_token_mean = (
            aggregate_ppo_stats["kl_token_sum"] / token_denominator
        )

        def moments(prefix):
            mean = (
                aggregate_ppo_stats[f"{prefix}_sum"] / token_denominator
            )
            variance = max(
                aggregate_ppo_stats[f"{prefix}_sq_sum"]
                / token_denominator
                - mean * mean,
                0.0,
            )
            return mean, math.sqrt(variance)

        value_mean = aggregate_ppo_stats["value_sum"] / token_denominator
        return_mean, return_std = moments("return")
        _, raw_advantage_std = moments("raw_advantage")
        residual_mean = return_mean - value_mean
        residual_variance = max(
            value_mse_mean - residual_mean * residual_mean,
            0.0,
        )
        return_variance = return_std * return_std
        explained_variance = (
            1.0 - residual_variance / return_variance
            if return_variance > 1e-12
            else 0.0
        )
        boundary_count = (
            aggregate_ppo_stats["terminated_count"]
            + aggregate_ppo_stats["truncated_count"]
        )
        result.update(
            {
                "segment_loss_mean": (
                    policy_mean
                    + self.args.value_loss_coef * value_loss_mean
                    + self.args.old_new_kl_coef * kl_trajectory_mean
                ),
                "segment_policy_loss_mean": policy_mean,
                "segment_value_loss_mean": value_loss_mean,
                "segment_kl_trajectory_mean": kl_trajectory_mean,
                "segment_kl_token_mean": kl_token_mean,
                "segment_clip_frac": (
                    aggregate_ppo_stats["clip_count"] / token_denominator
                ),
                "segment_value_prediction_mean": value_mean,
                "segment_return_mean": return_mean,
                "segment_raw_advantage_std": raw_advantage_std,
                "segment_explained_variance": explained_variance,
                "segment_bootstrap_fraction": (
                    aggregate_ppo_stats["truncated_count"]
                    / max(boundary_count, 1.0)
                ),
            }
        )
        entropy_token_count = aggregate_ppo_stats["policy_entropy_token_count"]
        if entropy_token_count:
            result["policy_entropy"] = aggregate_ppo_stats["policy_entropy_sum"] / entropy_token_count
        dist.barrier()
        return result

    # ---- weight-transfer setup (rank 0 only) ----

    def setup_transfer_endpoint(self):
        """Create the NCCL rendezvous endpoint for weight transfer."""
        assert self.rank == 0
        self.transfer_port = find_open_port()
        self.transfer_master_address = get_local_ip()
        return self.transfer_master_address, self.transfer_port

    def init_weight_transfer_group(self, transfer_world_size: int):
        """Join the weight-transfer NCCL group as rank 0 (the source)."""
        assert self.rank == 0
        self.model_update_group = NCCLWeightTransferEngine.trainer_init(
            dict(
                master_address=self.transfer_master_address,
                master_port=self.transfer_port,
                world_size=transfer_world_size,
            ),
        )

    def get_weight_metadata(self):
        """Return full policy weight names, dtypes, and shapes."""
        return self.weight_metadata

    # ---- collective ops (ALL FSDP ranks must call concurrently) ----

    def prepare_weight_sync(self, packed: bool = True) -> Dict[str, int]:
        """Release allocator cache and collectively validate sync headroom.

        This preflight must finish on every trainer before the vLLM receiver
        enters its update protocol. In particular, do not put this collective
        inside the lazy parameter iterator: an exception there would otherwise
        leave vLLM waiting forever for the next NCCL payload.
        """
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        free_bytes, _ = torch.cuda.mem_get_info(self.device)
        largest_parameter_bytes = max(
            int(param.numel()) * torch.float32.itemsize
            for _, param in self.policy_params
        )
        local_required_bytes = largest_parameter_bytes
        if self.rank == 0:
            largest_transfer_bytes = max(
                int(param.numel()) * self.transfer_dtype.itemsize
                for _, param in self.policy_params
            )
            local_required_bytes += largest_transfer_bytes
            if packed:
                local_required_bytes += self.weight_sync_packed_buffer_bytes
        local_required_bytes += self.weight_sync_safety_bytes

        min_free = torch.tensor(
            free_bytes,
            device=self.device,
            dtype=torch.int64,
        )
        max_required = torch.tensor(
            local_required_bytes,
            device=self.device,
            dtype=torch.int64,
        )
        dist.all_reduce(min_free, op=dist.ReduceOp.MIN, group=self.loss_pg)
        dist.all_reduce(
            max_required,
            op=dist.ReduceOp.MAX,
            group=self.loss_pg,
        )
        if int(min_free.item()) < int(max_required.item()):
            raise RuntimeError(
                "Insufficient free GPU memory for streamed full_tensor() "
                "after releasing the CUDA allocator cache: "
                f"required={int(max_required.item()) / 1024**3:.3f}GiB "
                f"minimum_free={int(min_free.item()) / 1024**3:.3f}GiB"
            )
        return {
            "minimum_free_bytes": int(min_free.item()),
            "required_bytes": int(max_required.item()),
        }

    def gather_and_broadcast_weights(self, packed: bool = True):
        """
        All-gather the full policy and broadcast it to vLLM.
        Only rank 0 performs the actual NCCL broadcast; others just
        participate in the FSDP all-gather.

        full_tensor() is a collective — all FSDP ranks must call it
        for each parameter in the same order.  Rank 0 additionally
        feeds each gathered tensor to the weight-transfer engine.
        """
        if self.rank == 0:
            def _full_param_iter():
                for name, param in self.policy_params:
                    gathered = param.full_tensor()
                    full_param = prepare_weight_for_transfer(
                        gathered,
                        self.transfer_dtype,
                    )
                    del gathered
                    yield from iter_vllm_loadable_weights(name, full_param)
                    del full_param

            trainer_args = NCCLTrainerSendWeightsArgs(
                group=self.model_update_group,
                packed=packed,
                packed_buffer_size_bytes=(
                    self.weight_sync_packed_buffer_bytes
                ),
                packed_num_buffers=1,
            )
            NCCLWeightTransferEngine.trainer_send_weights(
                iterator=_full_param_iter(),
                trainer_args=trainer_args,
            )
        else:
            for _, param in self.policy_params:
                full_param = param.full_tensor()
                del full_param
        critic_snapshot = None
        if getattr(self.args, "ppo_gae_mode", "jit") == "rollout":
            # Same stopped optimizer step as the policy broadcast above.
            # Keep the small FP32 head out of the policy loader/NCCL payload.
            state = {}
            for name, param in self.value_head_params:
                full_param = param.full_tensor()
                if self.rank == 0:
                    state[name] = full_param.detach().float().cpu().tolist()
                del full_param
            if self.rank == 0:
                critic_snapshot = {"state": state, "version": self.optimizer_step}
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        return critic_snapshot

    def save_checkpoint(self, checkpoint_dir: str, tag: str) -> Dict[str, Any]:
        """
        Save a HuggingFace-format full-model checkpoint.

        ``full_tensor()`` is collective for FSDP2 sharded parameters, so all
        ranks must call this method together. Rank 0 materializes CPU tensors
        and writes the checkpoint; other ranks only participate in all-gather.
        """
        if not checkpoint_dir:
            raise ValueError("checkpoint_dir must be non-empty")
        if not tag:
            raise ValueError("tag must be non-empty")

        output_dir = os.path.join(checkpoint_dir, tag)
        dist.barrier()
        if self.rank == 0:
            os.makedirs(output_dir, exist_ok=True)
            print(
                "[checkpoint] "
                f"Saving HuggingFace checkpoint to {output_dir} "
                f"(optimizer_step={self.optimizer_step})"
            )
        dist.barrier()

        state_dict = None
        value_head_state_dict = None
        if self.rank == 0:
            state_dict = {}
            if self.value_head is not None:
                value_head_state_dict = {}

        with torch.no_grad():
            for name, param in self.policy_params:
                full_param = param.full_tensor().detach()
                if self.rank == 0:
                    assert state_dict is not None
                    state_dict[name] = (
                        full_param.cpu().float().contiguous()
                    )
                del full_param

            # full_tensor() is collective. Every rank must traverse the
            # independently sharded Value Head parameters in identical order.
            for name, param in self.value_head_params:
                full_param = param.full_tensor().detach()
                if self.rank == 0:
                    assert value_head_state_dict is not None
                    value_head_state_dict[name] = (
                        full_param.cpu().float().contiguous()
                    )
                del full_param

        result = {
            "rank": self.rank,
            "checkpoint_dir": output_dir,
            "optimizer_step": self.optimizer_step,
            "saved": False,
            "critic_saved": False,
        }
        if self.rank == 0:
            assert state_dict is not None
            self.model.save_pretrained(
                output_dir,
                state_dict=state_dict,
                safe_serialization=True,
            )
            del state_dict
            self.tokenizer.save_pretrained(output_dir)

        critic_backbone = getattr(self, "critic_backbone", None)
        if critic_backbone is not None:
            # Gather after writing the actor so rank zero holds only one
            # full CPU state dictionary at a time. All ranks participate.
            critic_state = {}
            for name, param in critic_backbone.named_parameters():
                full_param = param.full_tensor().detach()
                if self.rank == 0:
                    critic_state[name] = full_param.cpu().float().contiguous()
                del full_param
            if self.rank == 0:
                critic_backbone.save_pretrained(
                    os.path.join(output_dir, "critic", "backbone"),
                    state_dict=critic_state,
                    safe_serialization=True,
                )
            del critic_state

        if self.rank == 0:
            trainer_state = {
                "optimizer_step": self.optimizer_step,
                "train_micro_step": self.train_micro_step,
                "train_window_step": getattr(self, "train_window_step", self.optimizer_step),
                "early_stop_kl": getattr(self.args, "early_stop_kl", 0.0),
                "token_level_filter": getattr(self.args, "token_level_filter", False),
                "token_filter_kl_threshold": getattr(self.args, "token_filter_kl_threshold", 0.01),
                "ppo_kl_loss_token_scope": "all_response_tokens",
                "fsdp_world_size": self.fsdp_world_size,
                "train_ep_size": self.args.train_ep_size,
                "rl_algorithm": self.args.rl_algorithm,
                "max_steps": self.args.max_steps,
                "stop_after_steps": getattr(self.args, "stop_after_steps", 0),
                "sync_every_optimizer_steps": self.args.sync_every_optimizer_steps,
                "global_batch_size": getattr(self.args, "global_batch_size", None),
                "grad_accum_steps": self.args.grad_accum_steps,
                "train_token_budget": self.args.train_token_budget,
                "train_max_sequences_per_pack": self.args.train_max_sequences_per_pack,
                "checkpoint_kind": "fp32_model_weights",
                "policy_storage_dtype": "float32",
                "policy_compute_dtype": self.compute_dtype_name,
                "gradient_reduce_dtype": "float32",
                "vllm_transfer_dtype": self.transfer_dtype_name,
            }
            if self.value_head is not None:
                assert value_head_state_dict is not None
                value_weights_path, value_config_path = (
                    save_value_head_checkpoint(
                        output_dir,
                        value_head_state_dict,
                        hidden_size=self.value_head.hidden_size,
                        bias=self.value_head.bias is not None,
                    )
                )
                trainer_state["critic"] = {
                    "architecture": "TokenValueHead",
                    "hidden_size": self.value_head.hidden_size,
                    "dtype": "float32",
                    "weights": os.path.relpath(
                        value_weights_path,
                        output_dir,
                    ),
                    "config": os.path.relpath(
                        value_config_path,
                        output_dir,
                    ),
                }
                if critic_backbone is not None:
                    trainer_state["critic"]["backbone"] = "critic/backbone"
                result["critic_saved"] = True
            state_path = os.path.join(output_dir, "trainer_state.json")
            with open(state_path, "w", encoding="utf-8") as file:
                json.dump(trainer_state, file, ensure_ascii=False, indent=2, sort_keys=True)
                file.write("\n")
            del value_head_state_dict
            result["saved"] = True
            print(f"[checkpoint] Saved checkpoint to {output_dir}")

        dist.barrier()
        return result


def create_async_engine(**kwargs):
    """Create an AsyncLLMEngine directly (no subclass needed)."""
    kwargs = _filter_async_engine_args(kwargs)
    engine_args = vllm.AsyncEngineArgs(**kwargs)
    vllm_config = engine_args.create_engine_config()
    executor_class = Executor.get_class(vllm_config)
    return vllm.AsyncLLMEngine(
        vllm_config=vllm_config,
        executor_class=executor_class,
        log_requests=engine_args.enable_log_requests,
        log_stats=not engine_args.disable_log_stats,
    )


def _filter_async_engine_args(kwargs: Dict) -> Dict:
    signature = inspect.signature(vllm.AsyncEngineArgs)
    if any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    ):
        return kwargs
    filtered = {
        key: value
        for key, value in kwargs.items()
        if key in signature.parameters
    }
    dropped = sorted(set(kwargs) - set(filtered))
    if dropped:
        print(f"[vllm] Ignoring unsupported AsyncEngineArgs: {dropped}")
    return filtered


@dataclass
class OnlineGenerationState:
    """Token-level state for one request across weight-update interruptions."""

    index: int
    input_ids: List[int]
    requested_max_tokens: int
    output_tokens: List[int] = field(default_factory=list)
    output_logprobs: List[float] = field(default_factory=list)
    output_versions: List[int] = field(default_factory=list)
    stop_reason: Literal["length", "stop", "tool_calls", "abort"] | None = None
    output_values: List[float] = field(default_factory=list)
    output_value_versions: List[int] = field(default_factory=list)
    kv_cache_recompute_seconds: float = 0.0
    kv_cache_recompute_count: int = 0

    @property
    def remaining_max_tokens(self) -> int:
        return max(0, self.requested_max_tokens - len(self.output_tokens))

    @property
    def restart_prompt_token_ids(self) -> List[int]:
        return self.input_ids + self.output_tokens


@dataclass
class InferenceResult:
    output_tokens: List[int]
    output_logprobs: List[float]
    output_versions: List[int]
    stop_reason: Literal["length", "stop", "tool_calls", "abort"] | None
    output_values: List[float] | None = None
    output_value_versions: List[int] | None = None


@ray.remote
class StatsActor:
    """Aggregate metrics over the latest window of reported episodes."""

    def __init__(self, window_size: int, active_timeout_seconds: float):
        self.worker_last_active = {}
        self.active_timeout_seconds = active_timeout_seconds
        self.tw_scores = deque(maxlen=window_size)
        self.tw_max_scores = deque(maxlen=window_size)
        self.tw_wins = deque(maxlen=window_size)
        self.tw_steps = deque(maxlen=window_size)
        self.tw_invalid_actions = deque(maxlen=window_size)
        self.tw_rewards = deque(maxlen=window_size)
        self.tw_base_action_rewards = deque(maxlen=window_size)
        self.tw_train_action_rewards = deque(maxlen=window_size)

    def add_textworld_episode(
        self,
        worker_id: int,
        score: float,
        max_score: float,
        won: bool,
        steps: int,
        invalid_actions: int,
        episode_reward: float | None = None,
        *,
        base_action_reward_stats: ActionRewardStats | None = None,
        train_action_reward_stats: ActionRewardStats | None = None,
    ) -> None:
        self.tw_scores.append(float(score))
        self.tw_max_scores.append(float(max_score))
        self.tw_wins.append(bool(won))
        self.tw_steps.append(int(steps))
        self.tw_invalid_actions.append(int(invalid_actions))
        # Keep missing/unfinished rewards aligned with the episode window.
        self.tw_rewards.append(
            float(episode_reward) if episode_reward is not None else None
        )
        self.tw_base_action_rewards.append(base_action_reward_stats)
        self.tw_train_action_rewards.append(train_action_reward_stats)
        self.worker_last_active[int(worker_id)] = time.time()

    def get_stats(self) -> Dict[str, float]:
        active_cutoff = time.time() - self.active_timeout_seconds
        active_workers = sum(
            last_active >= active_cutoff
            for last_active in self.worker_last_active.values()
        )
        tw_episode_count = len(self.tw_scores)
        tw_total_steps = sum(self.tw_steps)
        # Match Slime's per-episode normalization, including zero-max exclusion.
        normalized_scores = []
        for score, maximum in zip(self.tw_scores, self.tw_max_scores, strict=True):
            if not math.isfinite(score) or not math.isfinite(maximum) or maximum < 0:
                raise ValueError("Invalid TextWorld score/max_score")
            if maximum > 0:
                normalized_scores.append(score / maximum)
        episode_rewards = [reward for reward in self.tw_rewards if reward is not None]
        if any(not math.isfinite(reward) for reward in episode_rewards):
            raise ValueError("Invalid TextWorld episode reward")
        stats = {
            "active_workers": active_workers,
            "tw_win_rate": (
                sum(1 for won in self.tw_wins if won) / tw_episode_count
                if tw_episode_count else 0.0
            ),
            "tw_normalized_score": (
                sum(normalized_scores) / len(normalized_scores)
                if normalized_scores else 0.0
            ),
            "tw_reward_mean": (
                sum(episode_rewards) / len(episode_rewards)
                if episode_rewards else 0.0
            ),
            "tw_reward_episode_count": len(episode_rewards),
            "tw_invalid_action_rate": (
                sum(self.tw_invalid_actions) / tw_total_steps
                if tw_total_steps else 0.0
            ),
        }
        for reward_kind, window in (
            ("base", self.tw_base_action_rewards),
            ("train", self.tw_train_action_rewards),
        ):
            summary = summarize_action_rewards(
                episode for episode in window if episode is not None
            )
            stats.update({
                f"{ACTION_REWARD_METRICS_PREFIX}{reward_kind}/{name}": value
                for name, value in summary.items()
            })
        return stats


@ray.remote
class ReplayBufferActor:
    """Replay buffer that stores rollout-produced RL samples."""

    def __init__(self, capacity: int, rank: int):
        self.rank = int(rank)
        wait_for_selected_ray_actor_debugger("replay", self.rank)
        self.samples = deque(maxlen=capacity)

    def add_samples(self, samples: List[RLSample]) -> None:
        self.samples.extend(samples)

    def sample(self, batch_size: int) -> List[RLSample]:
        if batch_size < 1:
            return []
        sample_count = min(batch_size, len(self.samples))
        if sample_count == 0:
            return []
        return random.sample(list(self.samples), sample_count)

    def get_stats(self) -> Dict[str, int]:
        return {
            "size": len(self.samples),
            "capacity": self.samples.maxlen or 0,
        }


def _tokens_from_output(request_output) -> List[int]:
    if not getattr(request_output, "outputs", None):
        return []
    return list(getattr(request_output.outputs[0], "token_ids", []) or [])


def _logprobs_from_output(request_output, token_ids: List[int]) -> List[float]:
    if not getattr(request_output, "outputs", None):
        return []
    output = request_output.outputs[0]
    output_logprobs = getattr(output, "logprobs", None) or []
    logprobs = []
    for token_id, token_logprobs in zip(token_ids, output_logprobs):
        value = None
        if isinstance(token_logprobs, dict):
            value = token_logprobs.get(token_id)
            if value is None:
                value = token_logprobs.get(str(token_id))
        else:
            value = token_logprobs

        if hasattr(value, "logprob"):
            value = value.logprob
        if value is None:
            return []
        logprobs.append(float(value))
    return logprobs


def _finish_reason_from_output(request_output):
    if not getattr(request_output, "outputs", None):
        return None
    return getattr(request_output.outputs[0], "finish_reason", None)


def _normalize_stop_reason(stop_reason) -> Literal["length", "stop", "tool_calls", "abort"]:
    if stop_reason in ("length", "stop", "tool_calls", "abort"):
        return stop_reason
    if stop_reason in ("eos", "stop_token", "stop_sequence"):
        return "stop"
    return "abort"


class InterruptibleGenerationRunner:
    """Run vLLM requests that survive abort-based weight-update pauses."""

    def __init__(
        self,
        engine,
        temperature: float = 1.0,
        top_p: float | None = 1.0,
        stop_sequences: List[str] | None = None,
        collect_logprobs: bool = False,
        max_resubmit_retries: int = 200,
        rollout_critic: "RolloutCriticClient | None" = None,
    ):
        self.engine = engine
        self.temperature = temperature
        self.top_p = top_p
        self.stop_sequences = stop_sequences or ["</answer>"]
        self.collect_logprobs = collect_logprobs
        self.max_resubmit_retries = max_resubmit_retries
        self.rollout_critic = rollout_critic
        self.version = 0
        self.resume_event = asyncio.Event()
        self.resume_event.set()
        self._active_attempts = 0
        self._active_changed = asyncio.Condition()
        self.research_observer = None
        self.measure_kv_cache_recompute = False

    def pause(self) -> None:
        self.resume_event.clear()

    def resume(self) -> None:
        self.resume_event.set()

    # 新的engine.generate() attempt开始 +1
    async def _increment_active_attempts(self) -> None:
        async with self._active_changed:
            self._active_attempts += 1
            self._active_changed.notify_all()

    # 一个engine.generate() attempt 结束 -1
    async def _decrement_active_attempts(self) -> None:
        async with self._active_changed:
            self._active_attempts -= 1
            self._active_changed.notify_all()

    # 等待正在跑的 generate attempt 都结束,可能是正常结束，也可能是被abort打断
    async def wait_for_idle(self) -> None:
        async with self._active_changed:
            await self._active_changed.wait_for(lambda: self._active_attempts == 0)

    async def generate(self, state: OnlineGenerationState) -> OnlineGenerationState:
        previous_attempt_version = None
        for attempt in range(1, self.max_resubmit_retries + 1):
            # 如果当前正在weight update的attempt还没结束，就等着，不要开始新的generate attempt
            await self.resume_event.wait()

            remaining = state.remaining_max_tokens
            if remaining <= 0:
                state.stop_reason = "length"
                return state

            attempt_version = self.version
            measure_recompute = (
                self.measure_kv_cache_recompute
                and previous_attempt_version is not None
                and attempt_version != previous_attempt_version
                and bool(state.output_tokens)
            )
            previous_attempt_version = attempt_version
            sampling_kwargs = {
                "temperature": getattr(state, "sampling_temperature", self.temperature),
                "max_tokens": remaining,
                "stop": self.stop_sequences,
            }
            if self.top_p is not None:
                sampling_kwargs["top_p"] = self.top_p
            if self.collect_logprobs:
                sampling_kwargs["logprobs"] = 1
            if getattr(state, "sampling_seed", None) is not None:
                sampling_kwargs["seed"] = (state.sampling_seed + len(state.output_tokens)) % (2**63)
            sampling_params = SamplingParams(**sampling_kwargs)
            request_id = (
                f"online-sync-{state.index}-v{attempt_version}-"
                f"try{attempt}-{uuid.uuid4()}"
            )
            if self.rollout_critic is not None:
                request_id = f"{VALUE_REQUEST_PREFIX}{request_id}:"
            final_output = None
            request_finished = False
            attempt_prompt_token_ids = state.restart_prompt_token_ids

            await self._increment_active_attempts()
            values_requested = False
            try:
                if self.research_observer is not None:
                    self.research_observer.attempt_start(state, request_id)
                try:
                    async for request_output in self.engine.generate(
                        {"prompt_token_ids": attempt_prompt_token_ids,
                         **({"cache_salt": state.research_cache_salt} if hasattr(state, "research_cache_salt") else {})},
                        sampling_params,
                        request_id=request_id,
                    ):
                        final_output = request_output
                        if measure_recompute:
                            metrics = request_output.metrics
                            if (
                                metrics is not None
                                and metrics.num_generation_tokens > 0
                                and 0 < metrics.scheduled_ts <= metrics.first_token_ts
                            ):
                                state.kv_cache_recompute_seconds += (
                                    metrics.first_token_ts - metrics.scheduled_ts
                                )
                                state.kv_cache_recompute_count += 1
                                measure_recompute = False
                        if self.research_observer is not None:
                            self.research_observer.stream(state, request_id, request_output)
                        request_finished = bool(getattr(request_output, "finished", False))
                except asyncio.CancelledError:
                    raise
                except Exception:
                    if self.resume_event.is_set():
                        raise
                    final_output = None

                if final_output is None:
                    state.stop_reason = "abort"
                    continue

                attempt_tokens = _tokens_from_output(final_output)[:remaining]
                stop_reason = _normalize_stop_reason(_finish_reason_from_output(final_output))
                attempt_logprobs = []
                if attempt_tokens and self.collect_logprobs:
                    attempt_logprobs = _logprobs_from_output(
                        final_output,
                        attempt_tokens,
                    )[: len(attempt_tokens)]
                    if len(attempt_logprobs) != len(attempt_tokens):
                        state.stop_reason = "abort"
                        continue
                if self.rollout_critic is not None:
                    values_requested = True
                    attempt_values, attempt_value_versions = await self.rollout_critic.take(
                        request_id, len(attempt_tokens),
                    )
            finally:
                try:
                    if self.rollout_critic is not None and not values_requested:
                        await self.rollout_critic.take(request_id, 0)
                finally:
                    await self._decrement_active_attempts()

            if attempt_tokens:
                state.output_tokens.extend(attempt_tokens)
                state.output_logprobs.extend(attempt_logprobs)
                state.output_versions.extend(
                    self.research_observer.versions(request_id, attempt_tokens)
                    if self.research_observer is not None else
                    [attempt_version] * len(attempt_tokens)
                )
                if self.rollout_critic is not None:
                    state.output_values.extend(attempt_values)
                    state.output_value_versions.extend(attempt_value_versions)

            if len(state.output_tokens) >= state.requested_max_tokens:
                stop_reason = "length"

            state.stop_reason = stop_reason
            if stop_reason in ("stop", "tool_calls", "length"):
                return state

            if not request_finished or stop_reason == "abort":
                await asyncio.sleep(0)
                continue

            return state

        state.stop_reason = (
            "length" if state.remaining_max_tokens <= 0 else "abort"
        )
        print(
            "[generate] Request "
            f"{state.index} reached max_resubmit_retries="
            f"{self.max_resubmit_retries}; keeping partial output."
        )
        return state


class VLLMInferenceActor:
    """GPU Ray actor that owns vLLM and consumes tokenized rollout requests."""

    def __init__(
        self,
        args: argparse.Namespace,
        resolved_compute_dtype_name: str,
    ):
        wait_for_selected_ray_actor_debugger("infer", 0)
        if resolved_compute_dtype_name != "bfloat16":
            raise ValueError(
                "vLLM policy dtype must be bfloat16; got "
                f"{resolved_compute_dtype_name!r}."
            )
        engine_kwargs = dict(
            model=args.model_path,
            dtype=resolved_compute_dtype_name,
            trust_remote_code=args.trust_remote_code,
            enforce_eager=True,
            tensor_parallel_size=args.infer_tp_size,
            data_parallel_size=args.infer_size,
            enable_expert_parallel=getattr(args, "infer_expert_parallel", True),
            distributed_executor_backend="mp",
            data_parallel_backend="mp",
            gpu_memory_utilization=0.8,
            max_num_seqs=args.vllm_max_num_seqs,
            max_num_batched_tokens=args.vllm_max_num_batched_tokens,
            max_model_len=args.vllm_max_model_len,
            enable_prefix_caching=True,
            weight_transfer_config=WeightTransferConfig(backend="nccl"),
            load_format="dummy",
        )
        self.research = None
        if getattr(args, "research_config", None):
            from testForAcceRL.live import LiveInference, engine_kwargs as research_engine_kwargs
            engine_kwargs.update(research_engine_kwargs(args))
            self.research = LiveInference(args)
        if getattr(args, "ppo_gae_mode", "jit") == "rollout":
            engine_kwargs["worker_extension_cls"] = (
                "accerl_agent.rollout_critic_research.ResearchRolloutCriticWorker"
                if self.research is not None
                else "accerl_agent.rollout_critic.RolloutCriticWorkerExtension"
            )
        self.engine = create_async_engine(**engine_kwargs)
        self.rollout_critic = None
        if getattr(args, "ppo_gae_mode", "jit") == "rollout":
            self.rollout_critic = RolloutCriticClient(self.engine)
        self.runner = InterruptibleGenerationRunner(
            self.engine,
            temperature=args.infer_temperature,
            top_p=args.infer_top_p,
            stop_sequences=["\n"],
            collect_logprobs=True,
            rollout_critic=self.rollout_critic,
        )
        if self.research is not None:
            self.runner.research_observer = self.research
        self.active_generation_tasks = set()
        self.total_tokens = 0
        self.interval_request_count = 0
        self.interval_length_count = 0
        self.interval_started_at = time.perf_counter()
        self.next_request_index = 0
        self.stopped = False
        self.weight_sync_packed_buffer_bytes = (
            args.weight_sync_packed_buffer_bytes
        )

    async def request_generation(
        self,
        input_ids: List[int],
        infer_max_tokens: int,
        context: dict | None = None,
    ) -> InferenceResult:
        if self.stopped:
            raise RuntimeError("VLLMInferenceActor is stopped.")
        if self.research is not None:
            await self.research.accept.wait()
        request_index = self.next_request_index
        self.next_request_index += 1
        state = OnlineGenerationState(
            index=request_index,
            input_ids=list(input_ids),
            requested_max_tokens=int(infer_max_tokens),
        )
        if self.research is not None:
            if (context or {}).get("evaluation"):
                state.sampling_temperature = 0.0
                # Separate evaluation cache namespace: retained training KV
                # from B must not contaminate a fresh-current-policy score.
                state.research_cache_salt = f"independent-evaluation-v{self.runner.version}"
            self.research.begin(state, context)
        return await self._run_generation(state)

    async def _run_generation(
        self,
        state: OnlineGenerationState,
    ) -> InferenceResult:
        generation_task = asyncio.create_task(self.runner.generate(state))
        self.active_generation_tasks.add(generation_task)
        generation_task.add_done_callback(self.active_generation_tasks.discard)
        try:
            completed_state = await generation_task
        except asyncio.CancelledError:
            if not generation_task.done():
                generation_task.cancel()
            await asyncio.gather(generation_task, return_exceptions=True)
            raise

        result = InferenceResult(
            output_tokens=list(completed_state.output_tokens),
            output_logprobs=list(completed_state.output_logprobs),
            output_versions=list(completed_state.output_versions),
            stop_reason=completed_state.stop_reason,
            output_values=completed_state.output_values if self.rollout_critic is not None else None,
            output_value_versions=(
                completed_state.output_value_versions if self.rollout_critic is not None else None
            ),
        )
        if self.research is not None:
            self.research.complete(completed_state)
        if len(result.output_logprobs) != len(result.output_tokens):
            raise RuntimeError(
                "Inference output token/logprob lengths differ: "
                f"{len(result.output_tokens)} != {len(result.output_logprobs)}."
            )
        nonfinite_logprob_indices = [
            index
            for index, logprob in enumerate(result.output_logprobs)
            if not math.isfinite(float(logprob))
        ]
        if nonfinite_logprob_indices:
            raise RuntimeError(
                "Inference produced non-finite output logprobs at indices "
                f"{nonfinite_logprob_indices[:8]}."
            )
        self.total_tokens += len(result.output_tokens)
        self.interval_request_count += 1
        self.interval_length_count += result.stop_reason == "length"
        return result

    def begin_diagnostics_interval(self) -> Dict[str, int]:
        self.interval_request_count = 0
        self.interval_length_count = 0
        self.interval_started_at = time.perf_counter()
        return {"total_tokens": self.total_tokens}

    def end_diagnostics_interval(self) -> Dict[str, object]:
        return {
            "request_count": self.interval_request_count,
            "length_count": self.interval_length_count,
            "total_tokens": self.total_tokens,
            "elapsed_seconds": max(
                0.0,
                time.perf_counter() - self.interval_started_at,
            ),
        }

    async def pause_and_wait_idle(self) -> None:
        if self.research is not None and self.research.initialized:
            await self.research.pause(self)
            return
        self.runner.pause()
        await self.engine.pause_generation(mode="abort", clear_cache=True)
        await self.runner.wait_for_idle()

    async def resume_generation(self, increment_version: bool = False):
        if increment_version:
            self.runner.version += 1
        if self.research is not None:
            if not self.research.initialized:
                await self.engine.collective_rpc("research_initialize")
                self.research.initialized = True
            await self.research.resume(self)
        await self.engine.resume_generation()
        self.runner.resume()
        return self.runner.version

    async def update_rollout_critic(self, snapshot):
        if self.rollout_critic is None:
            raise RuntimeError("Unexpected critic snapshot in JIT GAE mode.")
        await self.rollout_critic.load(snapshot["state"], snapshot["version"])

    async def init_weight_transfer_engine(
        self,
        master_address: str,
        master_port: int,
        transfer_world_size: int,
    ):
        await self.engine.init_weight_transfer_engine(
            WeightTransferInitRequest(
                init_info=asdict(
                    NCCLWeightTransferInitInfo(
                        master_address=master_address,
                        master_port=master_port,
                        rank_offset=1,
                        world_size=transfer_world_size,
                    )
                )
            )
        )

    async def start_weight_update(self):
        await self.engine.start_weight_update()

    async def update_weights(
        self,
        names: List[str],
        dtype_names: List[str],
        shapes: List[List[int]],
        packed: bool = True,
    ):
        await self.engine.update_weights(
            WeightTransferUpdateRequest(
                update_info=asdict(
                    NCCLWeightTransferUpdateInfo(
                        names=names,
                        dtype_names=dtype_names,
                        shapes=shapes,
                        packed=packed,
                        packed_buffer_size_bytes=(
                            self.weight_sync_packed_buffer_bytes
                        ),
                        packed_num_buffers=1,
                    )
                )
            )
        )

    async def finish_weight_update(self):
        await self.engine.finish_weight_update()

    def get_stats(self):
        return {"total_tokens": self.total_tokens}

    async def shutdown(self):
        self.stopped = True
        self.runner.resume()
        for task in list(self.active_generation_tasks):
            if not task.done():
                task.cancel()
        if self.active_generation_tasks:
            await asyncio.gather(*self.active_generation_tasks, return_exceptions=True)
        if self.research is not None and self.research.initialized:
            await self.engine.collective_rpc("research_snapshot")
        await shutdown_vllm_engine(self.engine)
        return self.get_stats()


@dataclass
class TextWorldStepRecord:
    training_result: InferenceResult
    prompt_ids: List[int]
    reward: float
    potential_before: float | None = None
    potential_after: float | None = None
    executed_in_env: bool = False


@dataclass
class TextWorldTrajectoryState:
    env: Any
    obs: str
    infos: Dict
    latest_score: float
    step_records: List[TextWorldStepRecord] = field(default_factory=list)
    transcript_ids: List[int] = field(default_factory=list)
    invalid_actions: int = 0
    environment_steps: int = 0
    done: bool = False
    won: bool = False
    lost: bool = False
    termination_reason: TerminationReason | None = None
    telemetry_id: str = ""
    potential: TextWorldPotential | None = None


@dataclass
class TextWorldPendingRequest:
    state: TextWorldTrajectoryState
    prompt_obs: str
    prompt_infos: Dict
    input_ids: List[int]
    score_before: float


def load_textworld_game_files(args: argparse.Namespace) -> List[str]:
    manifest_path = getattr(args, "tw_game_manifest", None)
    if manifest_path:
        from framework_benchmark.prepare import verify_manifest
        with open(manifest_path) as stream:
            manifest = json.load(stream)
        verify_manifest(manifest)
        return [row["path"] for row in manifest["splits"]["train"]]
    pattern = os.path.join(args.tw_game_dir, args.tw_game_pattern)
    game_files = sorted(glob.glob(pattern))
    game_files = [path for path in game_files if os.path.isfile(path)]
    random.Random(args.seed).shuffle(game_files)
    if args.tw_game_limit is not None:
        game_files = game_files[: args.tw_game_limit]
    if not game_files:
        raise ValueError(
            "No TextWorld game files found: "
            f"tw_game_dir={args.tw_game_dir!r} "
            f"tw_game_pattern={args.tw_game_pattern!r}"
        )
    return game_files


def make_textworld_request_infos(*, pbrs_reward: bool = False) -> textworld.EnvInfos:
    return textworld.EnvInfos(
        objective=True,
        inventory=True,
        admissible_commands=True,
        score=True,
        max_score=True,
        won=True,
        lost=True,
        facts=pbrs_reward,
        extras=["ingredients"] if pbrs_reward else [],
    )


TEXTWORLD_SYSTEM_PROMPT = (
    "You are a TextWorld action selector. Reply with exactly one command "
    "from the admissible commands. Do not add explanations, punctuation, "
    "quotes, or a leading prompt marker."
)


@dataclass
class ParsedAction:
    normalized: str
    action: str | None


def _clean_action_text(text: str) -> str:
    first_line = text.splitlines()[0] if text.splitlines() else text
    cleaned = first_line.strip()
    for _ in range(4):
        cleaned = cleaned.strip()
        cleaned = cleaned.lstrip(">")
        cleaned = cleaned.strip()
        lower_cleaned = cleaned.lower()
        for prefix in (
            "action:",
            "command:",
            "assistant:",
            "answer:",
            "output:",
            "input:",
        ):
            if lower_cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix):]
                break
        else:
            break
    cleaned = cleaned.strip()
    cleaned = cleaned.rstrip(".")
    cleaned = cleaned.strip("'\"`")
    cleaned = cleaned.rstrip(".")
    cleaned = cleaned.strip("'\"`")
    return " ".join(cleaned.lower().split())


def parse_model_action(raw_text: str, admissible_commands: List[str]) -> ParsedAction:
    normalized = _clean_action_text(raw_text)
    command_by_normalized = {
        " ".join(command.lower().split()): command
        for command in admissible_commands
    }
    action = command_by_normalized.get(normalized)
    return ParsedAction(
        normalized=normalized,
        action=action,
    )


def format_textworld_user_content(obs: str, infos: Dict) -> str:
    objective = infos.get("objective") or ""
    inventory = infos.get("inventory") or ""
    admissible_commands = infos.get("admissible_commands", []) or []
    command_lines = "\n".join(f"- {command}" for command in admissible_commands)
    return (
        "Objective:\n"
        f"{objective}\n\n"
        "Observation:\n"
        f"{obs}\n\n"
        "Inventory:\n"
        f"{inventory}\n\n"
        "Admissible commands:\n"
        f"{command_lines}\n\n"
        "Return one command only."
    )


def format_textworld_illegal_action_feedback(action: str, obs: str, infos: Dict) -> str:
    return (
        f'Illegal action: "{action}" is not an admissible command.\n\n'
        + format_textworld_user_content(obs, infos)
    )


def encode_tokenizer_fragment(tokenizer, text: str) -> List[int]:
    try:
        return list(tokenizer.encode(text, add_special_tokens=False))
    except TypeError:
        return list(tokenizer.encode(text))


def format_textworld_transcript_user_suffix(
    user_content: str,
    tokenizer=None,
) -> str:
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        chat_template = getattr(tokenizer, "chat_template", "") or ""
        if "<|im_start|>" not in chat_template or "<|im_end|>" not in chat_template:
            raise ValueError(
                "--tw-history-token-window requires a Qwen-style "
                "<|im_start|>/<|im_end|> chat template when using "
                "apply_chat_template."
            )
        return (
            "<|im_end|>\n"
            f"<|im_start|>user\n{user_content}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

    return f"\n\nUser:\n{user_content}\n\nAssistant:"


def encode_textworld_transcript_user_suffix(
    user_content: str,
    tokenizer=None,
) -> List[int]:
    return encode_tokenizer_fragment(
        tokenizer,
        format_textworld_transcript_user_suffix(user_content, tokenizer=tokenizer),
    )


def format_textworld_prompt(obs: str, infos: Dict, tokenizer=None) -> str:
    user_prompt = format_textworld_user_content(obs, infos)
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            [
                {"role": "system", "content": TEXTWORLD_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
    return (
        f"System: {TEXTWORLD_SYSTEM_PROMPT}\n\n"
        f"User:\n{user_prompt}\n\n"
        "Assistant:"
    )


def _textworld_score(step_score, infos: Dict) -> float:
    value = infos.get("score", step_score)
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _textworld_max_score(infos: Dict) -> float:
    value = infos.get("max_score", 0)
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


@ray.remote(num_cpus=0)
class TextWorldGameSchedulerActor:
    """Serialize PPO game allocation across all asynchronous rollout workers."""

    def __init__(self, game_files: List[str], seed: int):
        self.queue = ShuffledGameQueue(game_files, seed)

    def get_batch(self, batch_size: int) -> List[str]:
        return self.queue.get_batch(batch_size)


class TextWorldRolloutWorkerActor:
    """CPU Ray actor that collects TextWorld episodes and optional RL samples."""

    def __init__(
        self,
        args: argparse.Namespace,
        infer_actor,
        worker_id: int,
        replay_buffer,
        stats_actor,
        game_scheduler=None,
    ):
        self.args = args
        self.infer_actor = infer_actor
        self.worker_id = int(worker_id)
        self.replay_buffer = replay_buffer
        self.stats_actor = stats_actor
        self.game_scheduler = game_scheduler
        self.research = None
        if getattr(args, "research_config", None):
            from testForAcceRL.live import recorder_for
            self.research = recorder_for(args, "evaluation" if worker_id < 0 else "rollout", worker_id)
        wait_for_selected_ray_actor_debugger("rollout", self.worker_id)
        self.tokenizer = build_tokenizer(args, log=False)
        self.game_files = load_textworld_game_files(args)
        request_infos = make_textworld_request_infos(
            pbrs_reward=getattr(args, "pbrs_reward", False) and self.worker_id >= 0,
        )
        self.game_env_ids = {
            game_file: textworld.gym.register_game(
                game_file,
                request_infos=request_infos,
                max_episode_steps=args.tw_max_episode_steps,
            )
            for game_file in self.game_files
        }
        self.stopped = False
        self.inference_wait_started_at = None
        self.begin_diagnostics_interval()
        if self._log_detail:
            print(
                "[tw-rollout] "
                f"worker={self.worker_id} loaded TextWorld games: "
                f"count={len(self.game_files)} "
                f"dir={args.tw_game_dir!r} pattern={args.tw_game_pattern!r}"
            )

    @property
    def _log_detail(self) -> bool:
        return self.worker_id == 0

    async def stop(self):
        self.stopped = True

    def begin_diagnostics_interval(self) -> None:
        now = time.perf_counter()
        self.interval_episode_count = 0
        self.interval_inference_wait_seconds = 0.0
        self.interval_history_limit_count = 0
        self.interval_environment_steps_sum = 0
        if self.inference_wait_started_at is not None:
            self.inference_wait_started_at = now
        self.interval_started_at = now

    def end_diagnostics_interval(self) -> Dict[str, object]:
        now = time.perf_counter()
        inference_wait_seconds = self.interval_inference_wait_seconds
        if self.inference_wait_started_at is not None:
            inference_wait_seconds += now - self.inference_wait_started_at
            self.inference_wait_started_at = now
        return {
            "episode_count": self.interval_episode_count,
            "inference_wait_seconds": inference_wait_seconds,
            "history_limit_count": self.interval_history_limit_count,
            "environment_steps_sum": self.interval_environment_steps_sum,
            "elapsed_seconds": max(
                0.0,
                now - self.interval_started_at,
            ),
        }

    def _compute_step_reward(
        self,
        score_before: float,
        score_after: float,
        won: bool,
        lost: bool,
    ) -> float:
        reward = score_after - score_before
        if won:
            reward += self.args.tw_win_bonus
        if lost:
            reward -= self.args.tw_lost_penalty
        return float(reward)

    def _initial_transcript_ids(self, obs: str, infos: Dict) -> List[int]:
        prompt = format_textworld_prompt(obs, infos, tokenizer=self.tokenizer)
        return list(self.tokenizer.encode(prompt))

    def _append_transcript_user_content(
        self,
        transcript_ids: List[int],
        user_content: str,
    ) -> None:
        transcript_ids.extend(
            encode_textworld_transcript_user_suffix(
                user_content,
                tokenizer=self.tokenizer,
            )
        )

    def _apply_textworld_action_result(
        self,
        pending: TextWorldPendingRequest,
        result: InferenceResult,
    ) -> None:
        state = pending.state
        potential_before = state.potential.value if state.potential is not None else None
        potential_after = potential_before
        admissible_commands = state.infos.get("admissible_commands", []) or []
        raw_text = self.tokenizer.decode(
            result.output_tokens,
            skip_special_tokens=True,
        )
        parsed_action = parse_model_action(raw_text, admissible_commands)
        if result.stop_reason == "abort":
            parsed_action = ParsedAction(
                normalized=parsed_action.normalized,
                action=None,
            )
        state.transcript_ids.extend(result.output_tokens)
        if parsed_action.action is not None:
            selected_action = parsed_action.action
            obs, step_score, done, infos = state.env.step(selected_action)
            state.environment_steps += 1
            if os.environ.get("TW_EVENT_DIR"):
                from framework_benchmark.events import emit
                emit({"kind": "env_step", "episode_id": state.telemetry_id,
                      "attempt": len(state.step_records), "evaluation": self.worker_id < 0})
            state.obs = obs
            state.infos = dict(infos)
            if state.potential is not None:
                potential_after = state.potential.update(state.infos)
            state.latest_score = _textworld_score(step_score, infos)
            state.done = bool(done)
            state.won = bool(infos.get("won", False))
            state.lost = bool(infos.get("lost", False))
            state.termination_reason = classify_textworld_termination_reason(
                won=state.won,
                lost=state.lost,
                done=state.done,
                environment_steps=state.environment_steps,
                max_episode_steps=self.args.tw_max_episode_steps,
            )
            if not state.done or state.termination_reason not in {"won", "lost"}:
                self._append_transcript_user_content(
                    state.transcript_ids,
                    format_textworld_user_content(state.obs, state.infos),
                )
            reward = self._compute_step_reward(
                pending.score_before,
                state.latest_score,
                state.won,
                state.lost,
            )
        else:
            state.invalid_actions += 1
            invalid_action = (
                parsed_action.normalized
                if parsed_action.normalized
                else raw_text.strip()
            )
            self._append_transcript_user_content(
                state.transcript_ids,
                format_textworld_illegal_action_feedback(
                    invalid_action,
                    pending.prompt_obs,
                    pending.prompt_infos,
                ),
            )
            reward = (
                0.0
                if result.stop_reason == "abort"
                else -self.args.tw_invalid_action_penalty
            )

        state.step_records.append(
            TextWorldStepRecord(
                training_result=result,
                prompt_ids=list(pending.input_ids),
                reward=reward,
                potential_before=potential_before,
                potential_after=potential_after,
                executed_in_env=parsed_action.action is not None,
            )
        )

    async def _run_textworld_step_batch(
        self,
        states: List[TextWorldTrajectoryState],
    ) -> int:
        if self.stopped:
            return 0

        active_states = [
            state
            for state in states
            if not state.done
            and len(state.step_records) < self.args.tw_max_episode_steps
        ]
        if not active_states:
            return 0

        pending = []  # 保存每个请求对应的业务上下文，用于结果返回后更新正确的 trajectory。
        request_refs = []  # 保存异步推理请求的“引用/句柄”，用于等待 vLLM 返回结果。
        for state in active_states:
            prompt_obs = state.obs
            prompt_infos = dict(state.infos)
            input_ids = list(state.transcript_ids)
            if len(input_ids) >= self.args.tw_history_token_window:
                state.done = True
                state.termination_reason = "history_limit"
                continue
            infer_max_tokens = min(
                self.args.infer_max_tokens,
                self.args.tw_history_token_window - len(input_ids),
            )
            request_refs.append(
                self.infer_actor.request_generation.remote(
                    list(input_ids),
                    infer_max_tokens,
                    **({"context": {"episode_id": state.telemetry_id,
                                     "environment_step": len(state.step_records),
                                     "evaluation": self.worker_id < 0}}
                       if self.research is not None else {}),
                )
            )
            # 当前 TextWorld step 中“已经提交推理、但结果尚未返回”的请求上下文列表。
            pending.append(
                TextWorldPendingRequest(
                    state=state,
                    prompt_obs=prompt_obs,
                    prompt_infos=prompt_infos,
                    input_ids=input_ids,
                    score_before=state.latest_score,
                )
            )

        if not request_refs:
            return len(active_states)

        self.inference_wait_started_at = time.perf_counter()
        try:
            generation_results = await asyncio.gather(*request_refs)
        finally:
            if self.inference_wait_started_at is not None:
                self.interval_inference_wait_seconds += (
                    time.perf_counter() - self.inference_wait_started_at
                )
                self.inference_wait_started_at = None
        for pending_request, result in zip(pending, generation_results):
            self._apply_textworld_action_result(
                pending_request,
                result,
            )

        return len(active_states)

    def _build_textworld_episode_rl_sample(
        self,
        state: TextWorldTrajectoryState,
        algorithm: Literal["ppo", "grpo"] | None = None,
        sample_advantage: float | None = None,
    ) -> RLSample | None:
        algorithm = self.args.rl_algorithm if algorithm is None else algorithm
        if algorithm not in {"ppo", "grpo"}:
            raise ValueError(f"Unsupported rl_algorithm: {algorithm}")
        rollout_gae = algorithm == "ppo" and getattr(self.args, "ppo_gae_mode", "jit") == "rollout"
        ppo_boundary_is_terminal = False
        terminal_record = None
        pbrs_enabled = algorithm == "ppo" and getattr(self.args, "pbrs_reward", False)
        pbrs_scale = getattr(self.args, "pbrs_reward_scale", 1.0)
        if algorithm == "ppo":
            if state.termination_reason is None:
                return None
            ppo_boundary_is_terminal = textworld_ppo_boundary_is_terminal(
                state.termination_reason
            )
            if rollout_gae and not ppo_boundary_is_terminal:
                print(
                    f"[tw-rollout] worker={self.worker_id} skipped rollout GAE replay sample: "
                    f"{state.termination_reason} requires a bootstrap value for the final observation."
                )
                return None
            if pbrs_enabled and ppo_boundary_is_terminal:
                # The final training transition may be followed by skipped outputs.
                terminal_record = next(
                    (
                        record
                        for record in reversed(state.step_records)
                        if record.training_result.output_tokens
                        and record.training_result.stop_reason != "abort"
                    ),
                    None,
                )
        input_ids: List[int] = []
        # Both algorithms retain only response metadata. Prompt, observation,
        # and aborted-generation tokens stay in input_ids without padded
        # label/logprob/version fields.
        response_spans: List[Tuple[int, int]] = []
        response_logprobs: List[float] = []
        response_rewards: List[float] = []
        response_values: List[float] = []
        behavior_version = -1
        value_version = -1

        for record in state.step_records:
            prompt_ids = list(record.prompt_ids)
            if len(input_ids) > len(prompt_ids):
                return None
            if prompt_ids[: len(input_ids)] != input_ids:
                return None
            prompt_delta = prompt_ids[len(input_ids):]
            if prompt_delta:
                input_ids.extend(prompt_delta)

            result = record.training_result
            if not result.output_tokens:
                continue
            output_tokens = list(result.output_tokens)
            if result.stop_reason == "abort":
                input_ids.extend(output_tokens)
                continue
            result_logprobs = list(result.output_logprobs)
            if len(result_logprobs) != len(result.output_tokens):
                return None
            if len(result.output_versions) != len(result.output_tokens):
                return None

            response_start = len(input_ids)
            input_ids.extend(output_tokens)
            if any(version < 0 for version in result.output_versions):
                return None
            response_spans.append((response_start, len(input_ids)))
            response_logprobs.extend(result_logprobs)
            behavior_version = max(
                behavior_version,
                max(result.output_versions),
            )
            if rollout_gae:
                values = result.output_values
                versions = result.output_value_versions
                if (
                    values is None
                    or versions is None
                    or len(values) != len(output_tokens)
                    or len(versions) != len(output_tokens)
                ):
                    raise RuntimeError(
                        "Rollout GAE requires one value and critic version per response token."
                    )
                if any(type(version) is not int or version < 0 for version in versions):
                    raise RuntimeError("Rollout GAE critic versions must be non-negative integers.")
                response_values.extend(values)
                value_version = max(value_version, max(versions))
            if algorithm == "ppo":
                reward = float(record.reward)
                if (
                    pbrs_enabled
                    and record.potential_before is not None
                    and record.potential_after is not None
                ):
                    potential_after = (
                        0.0 if record is terminal_record else record.potential_after
                    )
                    reward += pbrs_scale * token_pbrs_reward(
                        record.potential_before,
                        potential_after,
                        gamma_env=self.args.gae_gamma,
                        num_tokens=len(output_tokens),
                    )
                response_token_rewards = [0.0] * len(output_tokens)
                response_token_rewards[-1] = reward
                response_rewards.extend(response_token_rewards)

        final_delta: List[int] = []
        if algorithm == "ppo" and not ppo_boundary_is_terminal:
            final_transcript_ids = list(state.transcript_ids)
            if len(input_ids) > len(final_transcript_ids):
                return None
            if final_transcript_ids[: len(input_ids)] != input_ids:
                return None
            final_delta = final_transcript_ids[len(input_ids):]
            input_ids.extend(final_delta)
        if not input_ids:
            return None
        if len(input_ids) > self.args.tw_history_token_window:
            return None

        if algorithm == "ppo":
            if not response_spans:
                return None
            if not ppo_boundary_is_terminal and not final_delta:
                return None
            try:
                sample = RawPPOSample(
                    input_ids=input_ids,
                    response_spans=response_spans,
                    response_logprobs=response_logprobs,
                    response_rewards=response_rewards,
                    boundary_kind=(
                        "terminated"
                        if ppo_boundary_is_terminal
                        else "truncated"
                    ),
                    behavior_version=behavior_version,
                )
            except ValueError:
                return None
            if rollout_gae:
                sample = freeze_rollout_ppo_response_targets(
                    sample,
                    response_values,
                    value_version=value_version,
                    gamma=self.args.gae_gamma,
                    gae_lambda=self.args.gae_lambda,
                    action_discount=pbrs_enabled,
                )
            return sample
        else:
            if sample_advantage is None:
                raise ValueError("GRPO samples require a sample advantage.")
            if not response_spans:
                return None
            try:
                return GRPOSample(
                    input_ids=input_ids,
                    response_spans=response_spans,
                    response_logprobs=response_logprobs,
                    advantage=float(sample_advantage),
                    behavior_version=behavior_version,
                )
            except ValueError:
                return None

    @staticmethod
    def _ppo_environment_action_reward_stats(
        state: TextWorldTrajectoryState, sample: RawPPOSample,
    ) -> ActionRewardStats:
        retained_records = (
            record for record in state.step_records
            if record.training_result.output_tokens
            and record.training_result.stop_reason != "abort"
        )
        rewards = []
        response_offset = 0
        for record, (start, end) in zip(retained_records, sample.response_spans, strict=True):
            response_offset += end - start
            if record.executed_in_env:
                rewards.append(sample.response_rewards[response_offset - 1])
        return ActionRewardStats.from_rewards(rewards)

    def _compute_grpo_group_advantages(
        self,
        rewards: List[float],
    ) -> Tuple[float, float, List[float]]:
        if not rewards:
            return 0.0, 0.0, []
        mean = sum(rewards) / len(rewards)
        variance = sum((reward - mean) ** 2 for reward in rewards) / len(rewards)
        std = math.sqrt(variance)
        if len(rewards) <= 1 or std <= self.args.grpo_adv_eps:
            return mean, std, [0.0 for _ in rewards]
        return mean, std, [
            (reward - mean) / (std + self.args.grpo_adv_eps)
            for reward in rewards
        ]

    def _build_valid_grpo_group_samples(
        self,
        states: List[TextWorldTrajectoryState],
    ) -> List[GRPOSample]:
        """Filter invalid trajectories before normalizing group rewards."""
        valid_samples = []
        valid_returns = []
        for state in states:
            sample = self._build_textworld_episode_rl_sample(
                state=state,
                algorithm="grpo",
                sample_advantage=0.0,
            )
            if sample is None:
                continue
            valid_samples.append(sample)
            valid_returns.append(
                sum(record.reward for record in state.step_records)
            )

        _, _, advantages = self._compute_grpo_group_advantages(valid_returns)
        return [
            replace(sample, advantage=advantage)
            for sample, advantage in zip(valid_samples, advantages)
        ]

    async def _run_textworld_batch(self, game_files: List[str]) -> None:
        algorithm = self.args.rl_algorithm
        if algorithm not in {"ppo", "grpo"}:
            raise ValueError(f"Unsupported rl_algorithm: {algorithm}")
        if not game_files:
            raise ValueError("A TextWorld rollout batch requires at least one game")

        states: List[TextWorldTrajectoryState] = []

        try:
            for game_file in game_files:
                env_id = self.game_env_ids[game_file]
                env = textworld.gym.make(env_id)
                obs, infos = env.reset()
                transcript_ids = self._initial_transcript_ids(obs, infos)
                state = TextWorldTrajectoryState(
                    env=env,
                    obs=obs,
                    infos=dict(infos),
                    latest_score=_textworld_score(0, infos),
                    transcript_ids=transcript_ids,
                    won=bool(infos.get("won", False)),
                    lost=bool(infos.get("lost", False)),
                    telemetry_id=(str(uuid.uuid4()) if self.research is not None or os.environ.get("TW_EVENT_DIR") else ""),
                )
                states.append(state)
                if getattr(self.args, "pbrs_reward", False):
                    state.potential = TextWorldPotential.from_infos(state.infos)

            for _ in range(self.args.tw_max_episode_steps):
                active_count = await self._run_textworld_step_batch(
                    states=states,
                )
                if active_count == 0:
                    break

            # The outer loop counts model action attempts, including invalid
            # actions.  Classify exhausting that budget consistently for both
            # PPO and GRPO; TextWorld's wrapper limit is classified separately
            # from the successful environment-step count above.
            for state in states:
                if (
                    state.termination_reason is None
                    and len(state.step_records) >= self.args.tw_max_episode_steps
                ):
                    state.done = True
                    state.termination_reason = "step_limit"

            train_action_reward_stats: dict[int, ActionRewardStats] = {}
            if algorithm == "ppo":
                samples = []
                for episode_index, state in enumerate(states):
                    sample = self._build_textworld_episode_rl_sample(
                        state=state,
                        algorithm="ppo",
                    )
                    if os.environ.get("TW_EVENT_DIR"):
                        from framework_benchmark.events import accerl_episode
                        accerl_episode(state, sample)
                    if self.research is not None:
                        from testForAcceRL.live import attach_sample
                        sample = attach_sample(self.research, state, sample)
                    if sample is not None:
                        samples.append(sample)
                        train_action_reward_stats[episode_index] = (
                            self._ppo_environment_action_reward_stats(state, sample)
                        )
            else:
                samples = self._build_valid_grpo_group_samples(states)

            if samples:
                self.replay_buffer.add_samples.remote(samples)

            for episode_index, state in enumerate(states):
                self.interval_episode_count += 1
                self.interval_history_limit_count += (
                    state.termination_reason == "history_limit"
                )
                self.interval_environment_steps_sum += state.environment_steps
                base_action_reward_stats = None
                if state.termination_reason is not None:
                    base_action_reward_stats = ActionRewardStats.from_rewards(
                        record.reward for record in state.step_records if record.executed_in_env
                    )
                self.stats_actor.add_textworld_episode.remote(
                    self.worker_id,
                    state.latest_score,
                    _textworld_max_score(state.infos),
                    bool(state.won),
                    len(state.step_records),
                    state.invalid_actions,
                    episode_reward=(
                        sum(record.reward for record in state.step_records)
                        if state.termination_reason is not None else None
                    ),
                    base_action_reward_stats=base_action_reward_stats,
                    train_action_reward_stats=train_action_reward_stats.get(episode_index),
                )

        finally:
            for state in states:
                state.env.close()

    async def run(self) -> Dict[str, int]:
        if self.args.rl_algorithm == "ppo" and self.game_scheduler is None:
            raise RuntimeError("PPO rollout workers require the shared game scheduler")
        episode_index = 0
        episode_count = 0
        while not self.stopped:
            if self.args.rl_algorithm == "ppo":
                game_files = await self.game_scheduler.get_batch.remote(
                    self.args.rollout_batch_size
                )
            else:
                # GRPO compares repeated trajectories of the same game.
                game_file = self.game_files[
                    (self.worker_id + episode_index) % len(self.game_files)
                ]
                game_files = [game_file] * self.args.grpo_group_size
            if self.stopped:
                break
            await self._run_textworld_batch(game_files)
            episode_index += 1
            episode_count += len(game_files)

        print(
            f"[tw-rollout] worker={self.worker_id} stopped; "
            f"batches={episode_index} episodes={episode_count}"
        )
        return {"batches": episode_index, "episodes": episode_count}

    async def evaluate_fixed_games(self, optimizer_step: int) -> Dict:
        results = []
        for game_file in self.game_files:
            env = textworld.gym.make(self.game_env_ids[game_file])
            try:
                if hasattr(env, "seed"):
                    env.seed(self.args.seed)
                obs, infos = env.reset()
                state = TextWorldTrajectoryState(env=env, obs=obs, infos=dict(infos),
                    latest_score=_textworld_score(0, infos), transcript_ids=self._initial_transcript_ids(obs, infos),
                    telemetry_id="eval-" + str(uuid.uuid4()))
                for _ in range(self.args.tw_max_episode_steps):
                    if not await self._run_textworld_step_batch([state]):
                        break
                results.append({"game": game_file, "won": bool(state.won),
                                "score": state.latest_score, "max_score": _textworld_max_score(state.infos),
                                "steps": len(state.step_records), "invalid_actions": state.invalid_actions})
            finally:
                env.close()
        denominator = sum(row["max_score"] for row in results)
        metrics = {"optimizer_step": optimizer_step, "independent_eval": True, "temperature": 0.0,
                   "win_rate": sum(row["won"] for row in results) / len(results),
                   "normalized_score": sum(row["score"] for row in results) / denominator if denominator > 0 else 0.0,
                   "normalized_score_macro": sum(row["score"] / row["max_score"] if row["max_score"] > 0 else 0.0 for row in results) / len(results),
                   "score_aggregation": "sum(score)/sum(max_score) for independent evaluation; macro also reported",
                   "games": results}
        self.research.emit("evaluation", **metrics)
        return metrics


def summarize_weight_payload(dtype_names: List[str], shapes: List[List[int]]) -> float:
    total_weight_bytes = sum(
        math.prod(shape) * getattr(torch, dtype_name).itemsize
        for dtype_name, shape in zip(dtype_names, shapes)
    )
    return total_weight_bytes / 1024**3


async def sync_weights_to_vllm(
    infer_actor,
    fsdp_workers,
    transfer_world_size: int,
    packed: bool = True,
):
    names, dtype_names, shapes = ray.get(
        fsdp_workers[0].get_weight_metadata.remote()
    )
    validate_vllm_policy_weight_names(names)
    if not (len(names) == len(dtype_names) == len(shapes)):
        raise ValueError(
            "vLLM policy metadata lengths do not match: "
            f"names={len(names)} dtypes={len(dtype_names)} shapes={len(shapes)}"
        )
    model_gib = summarize_weight_payload(dtype_names, shapes)
    infer_payload_gib = model_gib * (transfer_world_size - 1)
    print(
        f"[sync] full-policy metadata: tensors={len(names)}, "
        f"logical_payload={model_gib:.3f} GiB, "
        f"aggregate_infer_payload={infer_payload_gib:.3f} GiB, "
        f"packed={packed}, "
        "critic_in_vllm_payload=False"
    )

    preflight_results = ray.get(
        [
            worker.prepare_weight_sync.remote(packed=packed)
            for worker in fsdp_workers
        ]
    )
    preflight = preflight_results[0]
    print(
        "[sync] weight-sync preflight complete: "
        f"minimum_free={preflight['minimum_free_bytes'] / 1024**3:.3f}GiB "
        f"required={preflight['required_bytes'] / 1024**3:.3f}GiB"
    )
    ray.get(infer_actor.start_weight_update.remote())
    t0 = time.perf_counter()
    broadcast_handles = [
        worker.gather_and_broadcast_weights.remote(packed=packed)
        for worker in fsdp_workers
    ]
    update_handle = infer_actor.update_weights.remote(
        names=names,
        dtype_names=dtype_names,
        shapes=shapes,
        packed=packed,
    )
    # Observe sender and receiver futures together. Waiting for vLLM first can
    # hide a trainer-side exception while the receiver waits for a payload that
    # will never arrive.
    pending_handles = [*broadcast_handles, update_handle]
    while pending_handles:
        ready_handles, pending_handles = ray.wait(
            pending_handles,
            num_returns=1,
        )
        ray.get(ready_handles[0])
    critic_snapshot = ray.get(broadcast_handles[0])
    if critic_snapshot is not None:
        ray.get(infer_actor.update_rollout_critic.remote(critic_snapshot))
        print(
            "[sync] rollout critic snapshot synchronized: "
            f"optimizer_step={critic_snapshot['version']} (FP32 Value Head)"
        )
    ray.get(infer_actor.finish_weight_update.remote())
    elapsed = time.perf_counter() - t0
    print(
        f"[sync] full-policy weight update complete: {elapsed:.3f}s, "
        f"model-sync throughput={model_gib / elapsed:.3f} GiB/s, "
        f"aggregate-infer throughput={infer_payload_gib / elapsed:.3f} GiB/s"
    )
    return elapsed


async def shutdown_vllm_engine(engine) -> None:
    """Shut down vLLM workers before Ray is torn down."""
    if engine is None:
        return

    shutdown = getattr(engine, "shutdown", None)
    if shutdown is None:
        return

    try:
        result = shutdown()
        if asyncio.iscoroutine(result) or isinstance(result, asyncio.Future):
            await result
        print("[cleanup] vLLM engine shut down.")
    except Exception as exc:
        print(f"[cleanup] Ignoring vLLM engine shutdown error: {exc!r}")


def save_run_config(args: argparse.Namespace) -> None:
    os.makedirs(args.log_dir, exist_ok=True)

    args_path = os.path.join(args.log_dir, "args.json")
    with open(args_path, "w", encoding="utf-8") as file:
        json.dump(vars(args), file, ensure_ascii=False, indent=2, sort_keys=True)
        file.write("\n")

    command_path = os.path.join(args.log_dir, "command.txt")
    command = format_shell_command(
        sys.argv,
        module="accerl_agent.run_agent_textworld",
    )
    with open(command_path, "w", encoding="utf-8") as file:
        file.write(command)
        file.write("\n")


def format_shell_command(
    argv: List[str],
    *,
    module: str | None = None,
) -> str:
    if not argv and module is None:
        return "python"

    if module is None:
        command = f"python {shlex.quote(argv[0])}"
        argument_start = 1
    else:
        command = f"python -m {shlex.quote(module)}"
        argument_start = 1 if argv else 0

    if len(argv) == argument_start:
        return command

    lines = [f"{command} \\"]
    parts: List[List[str]] = []
    idx = argument_start
    while idx < len(argv):
        part = argv[idx]
        if part.startswith("-") and idx + 1 < len(argv) and not argv[idx + 1].startswith("-"):
            parts.append([part, argv[idx + 1]])
            idx += 2
        else:
            parts.append([part])
            idx += 1

    for idx, part_group in enumerate(parts):
        line = "  " + " ".join(shlex.quote(part) for part in part_group)
        if idx + 1 < len(parts):
            line += " \\"
        lines.append(line)

    return "\n".join(lines)


def save_fsdp_checkpoint(
    fsdp_workers: List[Any],
    checkpoint_dir: str,
) -> str:
    results = ray.get([
        worker.save_checkpoint.remote(checkpoint_dir, "latest")
        for worker in fsdp_workers
    ])
    rank0_result = next(result for result in results if result["rank"] == 0)
    return str(rank0_result["checkpoint_dir"])


async def run_textworld_train(args: argparse.Namespace):
    if args.ray_address:
        ray.init(address=args.ray_address, _temp_dir=args.ray_temp_dir)
    else:
        ray.init(_temp_dir=args.ray_temp_dir)

    save_run_config(args)
    writer = SummaryWriter(args.log_dir)
    print(f"[metrics] TensorBoard log dir: {args.log_dir}")
    print(
        "[data] "
        "dataset=textworld "
        f"tw_game_dir={args.tw_game_dir!r} "
        f"tw_game_pattern={args.tw_game_pattern!r} "
        f"tw_game_limit={args.tw_game_limit} "
        f"tw_max_episode_steps={args.tw_max_episode_steps} "
        f"tw_history_token_window={args.tw_history_token_window} "
        f"max_length={args.max_length} "
        f"train_token_budget={args.train_token_budget} "
        f"train_ep_size={args.train_ep_size} "
        f"train_pack_candidate_pool_size={args.train_pack_candidate_pool_size} "
        f"global_batch_size={args.global_batch_size} "
        f"grad_accum_steps={args.grad_accum_steps} "
        f"early_stop_kl={args.early_stop_kl} "
        f"token_level_filter={args.token_level_filter} "
        f"token_filter_kl_threshold={getattr(args, 'token_filter_kl_threshold', 0.01)} "
        "ppo_kl_loss_token_scope=all_response_tokens "
        f"train_max_sequences_per_pack={args.train_max_sequences_per_pack} "
        "logprob_forward=response_only_lm_head "
        "ppo_forward_mode="
        f"{'selected_positions' if args.rl_algorithm == 'ppo' else 'inactive'} "
        "ppo_layout="
        f"{'packed' if args.rl_algorithm == 'ppo' else 'inactive'} "
        f"infer_tp_size={args.infer_tp_size} "
        f"infer_size={args.infer_size} "
        f"infer_max_tokens={args.infer_max_tokens} "
        f"vllm_max_model_len={args.vllm_max_model_len} "
        f"rollout_batch_size={args.rollout_batch_size} "
        f"rl_algorithm={args.rl_algorithm} "
        f"grpo_group_size={args.grpo_group_size} "
        f"gae_gamma={args.gae_gamma} "
        f"gae_discount_unit={'action' if args.pbrs_reward else 'token'} "
        f"gae_lambda={args.gae_lambda} "
        f"ppo_gae_mode={args.ppo_gae_mode} "
        f"pbrs_reward={args.pbrs_reward} "
        f"pbrs_reward_scale={args.pbrs_reward_scale} "
        f"value_loss_coef={args.value_loss_coef} "
        "ppo_advantage_normalization="
        f"{args.ppo_advantage_normalization} "
        f"tw_lost_penalty={args.tw_lost_penalty} "
        f"tw_invalid_action_penalty={args.tw_invalid_action_penalty}"
    )
    print(
        "[data] TextWorld full-history token-window transcript mode enabled: "
        f"window={args.tw_history_token_window}; rollout requests and "
        "episode-level training samples share one growing token transcript."
    )
    fsdp_workers = []
    replay_buffers = []
    infer_actor = None
    rollout_workers = []
    rollout_refs = []
    game_scheduler = None
    research_eval_worker = None
    research_config = None
    try:
        # Use local/shared model weights directly.
        print(f"[init] Loading local model from {args.model_path}")

        # FSDP rendezvous address (single-node) trainer内fsdp传输通道
        fsdp_master_addr = args.fsdp_master_addr or get_local_ip()
        fsdp_master_port = args.fsdp_master_port or find_open_port()

        replay_buffers = [
            ReplayBufferActor.remote(
                capacity=args.replay_capacity,
                rank=rank,
            )
            for rank in range(args.fsdp_world_size)
        ]
        stats_actor = StatsActor.remote(
            window_size=args.metrics_window_size,
            active_timeout_seconds=args.metrics_active_timeout_seconds,
        )
        print(
            "[replay] "
            f"Created {len(replay_buffers)} ReplayBufferActor instances "
            f"(capacity={args.replay_capacity} samples each, "
            f"min_replay_size_per_rank={args.min_replay_size_per_rank})."
        )

        # Launch FSDP training workers. Ray allocates 1 GPU per worker; vLLM's
        # internal DP placement groups will land on the remaining GPUs.
        remote_worker = ray.remote(num_gpus=1)(FSDPTrainWorker)
        fsdp_workers = [
            remote_worker.remote(
                args,
                rank,
                args.fsdp_world_size,
                fsdp_master_addr,
                fsdp_master_port,
                replay_buffers[rank],
            )
            for rank in range(args.fsdp_world_size)
        ]
        ray.get([w.get_rank.remote() for w in fsdp_workers])
        print(
            f"[init] {args.fsdp_world_size} FSDP training workers ready "
            f"(train_ep_size={args.train_ep_size})."
        )

        resolved_compute_dtype_name = ray.get(
            fsdp_workers[0].get_compute_dtype_name.remote()
        )
        print(
            "[init] Resolved policy precision: "
            "storage=float32 optimizer=float32 reduce=float32 "
            f"compute={resolved_compute_dtype_name} "
            f"vllm_transfer={resolved_compute_dtype_name}."
        )

        remote_infer_actor = ray.remote(
            num_gpus=args.infer_tp_size * args.infer_size,
        )(VLLMInferenceActor)
        infer_actor = remote_infer_actor.remote(
            args,
            resolved_compute_dtype_name,
        )

        remote_rollout_worker = ray.remote(
            num_gpus=0,
            max_concurrency=2, # 允许 run() 正在跑的时候，stop() 还能被执行。
        )(TextWorldRolloutWorkerActor)

        def check_rollout_workers() -> None:
            if not rollout_refs:
                return
            ready, _ = ray.wait(rollout_refs, num_returns=1, timeout=0.0)
            if ready:
                ray.get(ready[0])
                raise RuntimeError("A TextWorldRolloutWorkerActor exited unexpectedly.")

        # --- Weight-transfer setup ---
        print("[transfer] Setting up weight-transfer endpoint...")
        transfer_addr, transfer_port = ray.get(
            fsdp_workers[0].setup_transfer_endpoint.remote()
        )
        print(f"[transfer] Endpoint ready at {transfer_addr}:{transfer_port}")

        transfer_world_size = args.infer_tp_size * args.infer_size + 1
        print(
            f"[transfer] World size: {transfer_world_size} "
            f"(1 trainer + {args.infer_tp_size * args.infer_size} vLLM workers)"
        )

        print("[transfer] Initializing NCCL groups...")
        train_handle = fsdp_workers[0].init_weight_transfer_group.remote(
            transfer_world_size
        )
        ray.get(
            infer_actor.init_weight_transfer_engine.remote(
                master_address=transfer_addr,
                master_port=transfer_port,
                transfer_world_size=transfer_world_size,
            )
        )
        ray.get(train_handle)
        print("[transfer] NCCL groups initialized.")

        print("[sync] Initial full sync from FSDP to vLLM...")
        ray.get(infer_actor.pause_and_wait_idle.remote())
        await sync_weights_to_vllm(
            infer_actor=infer_actor,
            fsdp_workers=fsdp_workers,
            transfer_world_size=transfer_world_size,
            packed=True,
        )
        published_version = ray.get(infer_actor.resume_generation.remote(increment_version=False))
        print("[sync] Initial full sync complete; generation can start.")

        if getattr(args, "research_config", None):
            from testForAcceRL.telemetry import load_config
            research_config = load_config(args.research_config)
            eval_args = argparse.Namespace(**vars(args))
            # A training manifest must never override the independent evaluation directory.
            eval_args.tw_game_manifest = None
            eval_args.tw_game_dir = research_config["eval_game_dir"]
            eval_args.tw_game_limit = research_config.get("eval_games", 4)
            research_eval_worker = remote_rollout_worker.remote(eval_args, infer_actor, -1, None, None)
            ray.get(research_eval_worker.evaluate_fixed_games.remote(0))

        if args.rl_algorithm == "ppo":
            game_files = load_textworld_game_files(args)
            game_scheduler = TextWorldGameSchedulerActor.remote(game_files, args.seed)
            print(
                "[rollout] PPO game sampling: global_shuffled_epochs; "
                f"games_per_epoch={len(game_files)} "
                f"distinct_games_per_worker_batch<={args.rollout_batch_size}; "
                "each game is dispatched once per epoch, without a completion barrier."
            )

        rollout_workers = [
            remote_rollout_worker.remote(
                args,
                infer_actor,
                worker_id,
                replay_buffers[worker_id % args.fsdp_world_size],
                stats_actor,
                game_scheduler,
            )
            for worker_id in range(args.num_rollout_workers)
        ]
        rollout_refs = [worker.run.remote() for worker in rollout_workers]
        print(
            "[rollout] Started rollout workers while trainer runs; "
            f"num_rollout_workers={args.num_rollout_workers} "
            f"num_replay_buffers={len(replay_buffers)} "
            "replay_assignment=worker_id_mod_fsdp_world_size "
            f"rollout_batch_size={args.rollout_batch_size} "
            f"rl_algorithm={args.rl_algorithm} "
            f"grpo_group_size={args.grpo_group_size} "
            f"gae_gamma={args.gae_gamma} "
            f"gae_lambda={args.gae_lambda} "
            f"ppo_gae_mode={args.ppo_gae_mode} "
            f"value_loss_coef={args.value_loss_coef} "
            "ppo_advantage_normalization="
            f"{args.ppo_advantage_normalization} "
            f"infer_tp_size={args.infer_tp_size} "
            f"infer_size={args.infer_size} "
            f"infer_max_tokens={args.infer_max_tokens} "
            f"infer_temperature={args.infer_temperature} "
            f"infer_top_p={args.infer_top_p} "
            f"vllm_max_num_seqs={args.vllm_max_num_seqs} "
            f"vllm_max_num_batched_tokens={args.vllm_max_num_batched_tokens} "
            f"vllm_max_model_len={args.vllm_max_model_len}."
        )

        sync_rounds = 0
        latest_optimizer_step = 0
        last_checkpoint_step = None
        training_reached_max = False
        while not training_reached_max:
            if args.max_sync_rounds is not None and sync_rounds >= args.max_sync_rounds:
                print("[sync] max_sync_rounds reached; stopping before another training segment.")
                break
            check_rollout_workers()
            print(
                "[train] Launching trainer segment: "
                f"sync_every_optimizer_steps={args.sync_every_optimizer_steps}"
            )
            ray.get([
                worker.begin_diagnostics_interval.remote()
                for worker in rollout_workers
            ])
            infer_stats_start = ray.get(
                infer_actor.begin_diagnostics_interval.remote()
            )
            train_segment_start_time = time.perf_counter()
            train_handles = [
                worker.train_until_next_sync.remote(
                    args.sync_every_optimizer_steps,
                    trainer_version=published_version,
                )
                for worker in fsdp_workers
            ]
            train_future = asyncio.create_task(
                asyncio.to_thread(ray.get, train_handles)
            )
            summaries = await train_future
            train_segment_elapsed = time.perf_counter() - train_segment_start_time
            infer_diagnostics = ray.get(
                infer_actor.end_diagnostics_interval.remote()
            )
            infer_elapsed = float(infer_diagnostics["elapsed_seconds"])
            rollout_intervals = ray.get([
                worker.end_diagnostics_interval.remote()
                for worker in rollout_workers
            ])
            check_rollout_workers()
            rank0_summary = next(item for item in summaries if item["rank"] == 0)
            training_reached_max = bool(
                rank0_summary["reached_max_steps"]
                or rank0_summary["reached_stop_after_steps"]
            )
            latest_optimizer_step = int(rank0_summary["optimizer_step"])
            if rank0_summary["reached_stop_after_steps"]:
                print(
                    "[train] --stop-after-steps reached: "
                    f"optimizer_step={latest_optimizer_step}; "
                    f"learning-rate schedule max_steps={args.max_steps}."
                )
            if research_config is not None:
                elapsed = (time.monotonic_ns() - research_config["start_ns"]) / 1e9
                wall_limit = research_config.get("max_wall_seconds")
                gpu_limit = research_config.get("max_gpu_hours")
                if ((wall_limit is not None and elapsed >= wall_limit) or
                    (gpu_limit is not None and elapsed * len(research_config["gpus"]) / 3600 >= gpu_limit)):
                    # Stop at a collective optimizer boundary, then publish and
                    # independently evaluate the final policy before cleanup.
                    training_reached_max = True
            if rank0_summary["optimizer_steps_run"] <= 0 and rank0_summary["train_windows_run"] <= 0:
                print("[train] No optimizer steps left; stopping sync loop.")
                break

            infer_delta_tokens = (
                infer_diagnostics["total_tokens"]
                - infer_stats_start["total_tokens"]
            )
            infer_tokens_per_sec = infer_delta_tokens / max(infer_elapsed, 1e-9)
            infer_request_count = float(infer_diagnostics["request_count"])
            rollout_episode_count = sum(
                float(interval["episode_count"])
                for interval in rollout_intervals
            )
            rollout_total_worker_seconds = sum(
                float(interval["elapsed_seconds"])
                for interval in rollout_intervals
            )
            rollout_inference_wait_seconds = sum(
                float(interval["inference_wait_seconds"])
                for interval in rollout_intervals
            )
            rollout_history_limit_count = sum(
                float(interval["history_limit_count"])
                for interval in rollout_intervals
            )
            rollout_environment_steps = sum(
                float(interval["environment_steps_sum"])
                for interval in rollout_intervals
            )
            replay_stats = ray.get([
                worker.get_replay_stats.remote()
                for worker in fsdp_workers
            ])
            rollout_stats = ray.get(stats_actor.get_stats.remote())
            total_replay_size = sum(int(stats["size"]) for stats in replay_stats)
            total_replay_capacity = sum(int(stats["capacity"]) for stats in replay_stats)
            replay_fill_ratio = (
                total_replay_size / total_replay_capacity
                if total_replay_capacity > 0 else 0.0
            )
            train_loss_mean = float(rank0_summary["segment_loss_mean"])
            policy_loss_mean = float(
                rank0_summary["segment_policy_loss_mean"]
            )
            value_loss_mean = float(rank0_summary["segment_value_loss_mean"])
            kl_token_mean = float(rank0_summary["segment_kl_token_mean"])
            kl_trajectory_mean = float(
                rank0_summary["segment_kl_trajectory_mean"]
            )
            clip_fraction = float(rank0_summary["segment_clip_frac"])
            if research_config is not None:
                from testForAcceRL.telemetry import Recorder
                Recorder(research_config, "driver").publish_control(trainer_behavior_kl_proxy=kl_token_mean)
            version_lag_mean = float(
                rank0_summary["segment_version_lag_mean"]
            )
            segment_valid_tokens = float(
                rank0_summary["segment_valid_tokens"]
            )
            train_tokens_per_sec = (
                segment_valid_tokens
                / max(train_segment_elapsed, 1e-9)
            )
            tb_step = rank0_summary["train_window_step"]
            writer.add_scalar("Train/OptimizerStep", rank0_summary["optimizer_step"], tb_step)
            writer.add_scalar("Train/SkippedWindows", rank0_summary["skipped_windows"], tb_step)
            if args.rl_algorithm == "ppo":
                writer.add_scalar("Train/K2KL", rank0_summary["segment_k2_kl"], tb_step)
                writer.add_scalar("Train/K3KL", rank0_summary["segment_k3_kl"], tb_step)
            if args.early_stop_kl > 0 and not args.token_level_filter:
                writer.add_scalar("Train/K2KLMaxMicrobatch", rank0_summary["segment_k2_kl_max_microbatch"], tb_step)
                writer.add_scalar("Train/EarlyStopFraction", rank0_summary["segment_early_stop_fraction"], tb_step)
            if args.token_level_filter:
                for name, value in rank0_summary.items():
                    if name.startswith("token_filter/"):
                        writer.add_scalar("Train/" + name, value, tb_step)
            writer.add_scalar(
                "TextWorld/NormalizedScore",
                rollout_stats["tw_normalized_score"],
                tb_step,
            )
            writer.add_scalar(
                "TextWorld/WinRate",
                rollout_stats["tw_win_rate"],
                tb_step,
            )
            writer.add_scalar(
                "TextWorld/Reward",
                rollout_stats["tw_reward_mean"],
                tb_step,
            )
            writer.add_scalar(
                "TextWorld/RewardEpisodes",
                rollout_stats["tw_reward_episode_count"],
                tb_step,
            )
            writer.add_scalar(
                "TextWorld/InvalidActionRate",
                rollout_stats["tw_invalid_action_rate"],
                tb_step,
            )
            for tag, value in rollout_stats.items():
                if tag.startswith(ACTION_REWARD_METRICS_PREFIX):
                    writer.add_scalar(tag, value, tb_step)
            writer.add_scalar("Replay/FillRatio", replay_fill_ratio, tb_step)
            if rank0_summary["optimizer_steps_run"] > 0:
                writer.add_scalar(
                    "Replay/TrainSampleTrainerVersionLagMean",
                    version_lag_mean,
                    tb_step,
                )
            writer.add_scalar(
                "Rollout/ActiveWorkers",
                rollout_stats["active_workers"],
                tb_step,
            )
            writer.add_scalar(
                "Train/PolicyLoss",
                policy_loss_mean,
                tb_step,
            )
            writer.add_scalar(
                "KL/OldNewK3TrajectoryMean",
                kl_trajectory_mean,
                tb_step,
            )
            writer.add_scalar(
                "Train/LearningRate",
                rank0_summary["learning_rate"],
                tb_step,
            )
            writer.add_scalar("Train/TokensPerSec", train_tokens_per_sec, tb_step)
            writer.add_scalar(
                "Train/PackTokenUtilization",
                rank0_summary["segment_pack_token_utilization"],
                tb_step,
            )
            writer.add_scalar(
                "Train/EpisodeUsesPerUpdate",
                rank0_summary["segment_episode_uses_per_update"],
                tb_step,
            )
            writer.add_scalar(
                "Train/MicrobatchesPerRank",
                rank0_summary["segment_microbatches_per_rank_mean"],
                tb_step,
            )
            writer.add_scalar(
                "Train/InputTokenUsesPerUpdate",
                rank0_summary["segment_input_token_uses_per_update"],
                tb_step,
            )
            if args.train_ep_size > 1:
                ep_tags = {
                    "EP/AssignmentCount": "segment_ep_assignment_count",
                    "EP/LoadMaxOverMean": "segment_ep_load_max_over_mean",
                    "EP/ReceiveMaxOverMean": "segment_ep_recv_max_over_mean",
                    "EP/ZeroExpertFraction": "segment_ep_zero_expert_fraction",
                }
                for tag, summary_key in ep_tags.items():
                    writer.add_scalar(
                        tag,
                        float(rank0_summary[summary_key]),
                        tb_step,
                    )
            if args.clip_mode == "ppo":
                writer.add_scalar(
                    "Clip/PPOClipFrac",
                    clip_fraction,
                    tb_step,
                )
            if args.rl_algorithm == "ppo":
                writer.add_scalar(
                    "Train/ValueLoss",
                    value_loss_mean,
                    tb_step,
                )
                ppo_metric_tags = {
                    "Value/PredictionMean": "segment_value_prediction_mean",
                    "Value/ReturnMean": "segment_return_mean",
                    "Value/ExplainedVariance": "segment_explained_variance",
                    "PPO/BootstrapFraction": "segment_bootstrap_fraction",
                    "PPO/RawAdvantageStd": "segment_raw_advantage_std",
                }
                for tag, summary_key in ppo_metric_tags.items():
                    writer.add_scalar(
                        tag,
                        float(rank0_summary[summary_key]),
                        tb_step,
                    )
            writer.add_scalar("Infer/TokensPerSec", infer_tokens_per_sec, tb_step)
            infer_metric_values = {
                "Infer/LengthRate": (
                    float(infer_diagnostics["length_count"])
                    / max(infer_request_count, 1.0)
                ),
            }
            rollout_metric_values = {
                "Rollout/EpisodesPerSec": (
                    rollout_episode_count
                    / max(
                        rollout_total_worker_seconds
                        / max(len(rollout_intervals), 1),
                        1e-9,
                    )
                ),
                "Rollout/InferenceWaitFraction": (
                    rollout_inference_wait_seconds
                    / max(rollout_total_worker_seconds, 1e-9)
                ),
                "Rollout/HistoryLimitRate": (
                    rollout_history_limit_count
                    / max(rollout_episode_count, 1.0)
                ),
                "Rollout/EnvironmentStepsPerEpisodeMean": (
                    rollout_environment_steps
                    / max(rollout_episode_count, 1.0)
                ),
            }
            for tag, value in {
                **infer_metric_values,
                **rollout_metric_values,
            }.items():
                writer.add_scalar(tag, float(value), tb_step)
            print(
                "[metrics] "
                f"step={tb_step} loss={train_loss_mean:.6f} "
                f"kl_token={kl_token_mean:.6f} "
                + (
                    f"kl_trajectory={kl_trajectory_mean:.6f} "
                    if kl_trajectory_mean is not None
                    else ""
                )
                + f"clip={clip_fraction:.4f} "
                f"train_tokens_per_sec={train_tokens_per_sec:.2f} "
                f"infer_tokens_per_sec={infer_tokens_per_sec:.2f} "
                f"score={rollout_stats['tw_normalized_score']:.4f} "
                f"reward={rollout_stats['tw_reward_mean']:.6f}"
            )
            writer.flush()

            if rank0_summary["optimizer_steps_run"] <= 0:
                print("[train] All attempted windows discarded; weights/EMA unchanged, no publication.")
                if training_reached_max:
                    if research_eval_worker is not None:
                        ray.get(research_eval_worker.evaluate_fixed_games.remote(latest_optimizer_step))
                    break
                continue

            if (
                args.save_checkpoint
                and args.checkpoint_every_sync_rounds > 0
                and (sync_rounds + 1) % args.checkpoint_every_sync_rounds == 0
            ):
                checkpoint_path = save_fsdp_checkpoint(
                    fsdp_workers=fsdp_workers,
                    checkpoint_dir=args.checkpoint_dir,
                )
                last_checkpoint_step = latest_optimizer_step
                print(f"[checkpoint] Periodic checkpoint ready: {checkpoint_path}")

            sync_rounds += 1
            print(
                f"[sync] Round {sync_rounds}: pausing generation for "
                "full-policy weight update..."
            )
            ray.get(infer_actor.pause_and_wait_idle.remote())

            sync_elapsed_seconds = await sync_weights_to_vllm(
                infer_actor=infer_actor,
                fsdp_workers=fsdp_workers,
                transfer_world_size=transfer_world_size,
                packed=True,
            )
            writer.add_scalar("Sync/ElapsedSeconds", sync_elapsed_seconds, tb_step)
            writer.flush()
            published_version = ray.get(
                infer_actor.resume_generation.remote(increment_version=True)
            )
            if research_eval_worker is not None and (
                latest_optimizer_step % research_config.get("eval_every_steps", 5) == 0 or training_reached_max
            ):
                ray.get(research_eval_worker.evaluate_fixed_games.remote(latest_optimizer_step))
            print(
                f"[sync] Round {sync_rounds}: resumed generation with "
                f"weight version {published_version}."
            )

        print(
            "[rollout] Trainer finished or sync loop stopped; stopping "
            "rollout workers after their current batch."
        )
        ray.get([worker.stop.remote() for worker in rollout_workers])
        ready, pending_rollouts = ray.wait(
            rollout_refs,
            num_returns=len(rollout_refs),
            timeout=args.rollout_stop_timeout,
        )
        if pending_rollouts:
            print(
                "[cleanup] Cancelling rollout worker run refs: "
                f"ready={len(ready)} pending={len(pending_rollouts)}"
            )
            for ref in pending_rollouts:
                try:
                    ray.cancel(ref)
                except Exception as exc:
                    print(f"[cleanup] Ignoring rollout cancel error: {exc!r}")
        if (
            args.save_checkpoint
            and latest_optimizer_step > 0
            and last_checkpoint_step != latest_optimizer_step
        ):
            checkpoint_path = save_fsdp_checkpoint(
                fsdp_workers=fsdp_workers,
                checkpoint_dir=args.checkpoint_dir,
            )
            last_checkpoint_step = latest_optimizer_step
            print(f"[checkpoint] Final checkpoint ready: {checkpoint_path}")
    finally:
        if rollout_workers:
            try:
                ray.get([worker.stop.remote() for worker in rollout_workers])
            except Exception as exc:
                print(f"[cleanup] Ignoring rollout stop error: {exc!r}")
        for ref in rollout_refs:
            try:
                ray.cancel(ref)
            except Exception as exc:
                print(f"[cleanup] Ignoring rollout cancel error: {exc!r}")
        if infer_actor is not None:
            try:
                ray.get(infer_actor.shutdown.remote())
            except Exception as exc:
                print(f"[cleanup] Ignoring InferActor shutdown error: {exc!r}")
        if research_eval_worker is not None:
            ray.kill(research_eval_worker, no_restart=True)
        if game_scheduler is not None:
            ray.kill(game_scheduler, no_restart=True)
        if fsdp_workers:
            if sys.exc_info()[0] is not None:
                # A peer can still be blocked in a collective after a rank OOM.
                for worker in fsdp_workers:
                    ray.kill(worker, no_restart=True)
            else:
                try:
                    ray.get([worker.close.remote() for worker in fsdp_workers])
                except Exception as exc:
                    print(f"[cleanup] Ignoring FSDP worker close error: {exc!r}")
        writer.close()
        ray.shutdown()


def parse_args(argv=None, *, require_textworld=True) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a minimal Ray FSDP trainer + vLLM interruptible inference "
            "NCCL weight-sync demo."
        )
    )
    parser.add_argument("--research-config", default=None, help="Opt-in real experiment telemetry and ABC sync policy JSON.")
    parser.add_argument("--tw-game-manifest", default=None, help="Frozen benchmark game manifest; overrides training game selection, independently of --seed.")
    parser.add_argument(
        "--model-path",
        required=True,
        help="Required local HuggingFace model path.",
    )
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=("bfloat16",),
        help="Training compute and vLLM transfer dtype; only bfloat16 is supported.",
    )
    parser.add_argument(
        "--tw-game-dir",
        required=require_textworld,
        help="Directory containing TextWorld .z8 games.",
    )
    parser.add_argument(
        "--tw-game-pattern",
        default="*.z8",
        help="Glob pattern for TextWorld games under --tw-game-dir.",
    )
    parser.add_argument(
        "--tw-game-limit",
        type=int,
        default=None,
        help="Optional maximum number of TextWorld games to load.",
    )
    parser.add_argument(
        "--tw-max-episode-steps",
        type=int,
        default=20,
        help="Maximum TextWorld environment steps per episode.",
    )
    parser.add_argument(
        "--tw-history-token-window",
        type=int,
        default=2048,
        help=(
            "Total token window for TextWorld full-history episode transcripts."
        ),
    )
    parser.add_argument(
        "--rl-algorithm",
        type=str,
        default="grpo",
        choices=("ppo", "grpo"),
        help=(
            "RL algorithm. 'ppo' computes token TD(lambda) targets from the "
            "current Value Head when replay is sampled; 'grpo' uses "
            "group-normalized trajectory advantages."
        ),
    )
    parser.add_argument(
        "--gae-gamma",
        type=float,
        default=1.0,
        help="PPO discount per valid response token, or per action with --pbrs-reward.",
    )
    parser.add_argument(
        "--tw-win-bonus",
        type=float,
        default=1.0,
        help="Extra reward added to the terminal winning TextWorld step.",
    )
    parser.add_argument(
        "--tw-lost-penalty",
        type=float,
        default=0.0,
        help="Penalty subtracted from the terminal losing TextWorld step.",
    )
    parser.add_argument(
        "--tw-invalid-action-penalty",
        type=float,
        default=0.0,
        help=(
            "Penalty subtracted when the model emits an invalid TextWorld "
            "command. Generation aborts caused by synchronization are not "
            "penalized."
        ),
    )
    parser.add_argument(
        "--pbrs-reward",
        action="store_true",
        help="Add recipe milestone shaping and apply PPO discount once per TextWorld action.",
    )
    parser.add_argument(
        "--pbrs-reward-scale",
        type=float,
        default=1.0,
        help="Multiplier for the shaping term when --pbrs-reward is enabled.",
    )
    parser.add_argument(
        "--grpo-group-size",
        type=int,
        default=None,
        help=(
            "Number of complete trajectories sampled per GRPO group. Defaults "
            "to --rollout-batch-size."
        ),
    )
    parser.add_argument(
        "--grpo-adv-eps",
        type=float,
        default=1e-8,
        help="Epsilon used when normalizing GRPO group advantages.",
    )
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument(
        "--train-max-sequences-per-pack",
        type=int,
        default=None,
        help=(
            "Maximum number of independent RLSamples in one packed training "
            "microbatch; 0 means token-budget only. Defaults to 0 with "
            "--global-batch-size, otherwise 16."
        ),
    )
    parser.add_argument(
        "--train-token-budget",
        type=int,
        required=True,
        help=(
            "Maximum real tokens in one packed training microbatch; must be "
            ">= --max-length."
        ),
    )
    parser.add_argument(
        "--train-pack-candidate-pool-size",
        type=int,
        default=None,
        help=(
            "Replay candidates retained locally for length-aware packing. "
            "Used only in fixed-pack mode; fixed-episode mode packs the whole "
            "rank-local episode quota."
        ),
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=5000,
        help="Maximum optimizer steps and total steps for learning-rate scheduling.",
    )
    parser.add_argument(
        "--stop-after-steps",
        type=int,
        default=0,
        help=(
            "Stop after this many optimizer updates without changing the "
            "learning-rate schedule defined by --max-steps. 0 disables early stopping."
        ),
    )
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument(
        "--lr-warmup-steps",
        type=int,
        default=500,
        help=(
            "Optimizer steps used for linear learning-rate warmup before "
            "cosine decay to 0."
        ),
    )
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument(
        "--early-stop-kl", type=float, default=0.0,
        help=(
            "PPO/GIPO K2 guard: reject the entire optimizer window if any "
            "pack's global response-token mean of half squared log-ratio "
            "exceeds this threshold. Complete zero-loss backward, discard "
            "gradients, and skip optimizer/LR/EMA updates. 0 disables it."
        ),
    )
    parser.add_argument(
        "--token-level-filter", action="store_true", default=False,
        help=(
            "Mask the policy loss of rank-local PPO action tokens whose half squared log-ratio exceeds "
            "--token-filter-kl-threshold "
            "instead of the --early-stop-kl window guard. Keep raw differentiable K3 "
            "regularization on all response tokens, original loss normalizers, "
            "Critic training and the full microbatch/update schedule."
        ),
    )
    parser.add_argument(
        "--token-filter-kl-threshold", type=float, default=0.01,
        help=(
            "Per-token K2 threshold used with --token-level-filter (default: 0.01). "
            "Independent of --early-stop-kl. Must be finite and nonnegative; "
            "0 retains only exact zero log-ratios, rather than disabling filtering."
        ),
    )
    batch_mode = parser.add_mutually_exclusive_group()
    batch_mode.add_argument(
        "--global-batch-size",
        type=int,
        default=None,
        help=(
            "Exact global episode uses per optimizer update. Must be divisible "
            "by --fsdp-world-size. Pack count/gradient accumulation is dynamic. "
            "Replay reuse is unchanged; this does not imply unique episodes."
        ),
    )
    batch_mode.add_argument(
        "--grad-accum-steps",
        type=int,
        default=None,
        help=(
            "Legacy fixed number of packs per rank/update (default 8 without "
            "--global-batch-size). Mutually exclusive with fixed-episode batching."
        ),
    )
    parser.add_argument(
        "--clip-mode",
        type=str,
        default="ppo",
        choices=["ppo", "gipo", "sapo"],
        help="Policy objective clipping mode.",
    )
    parser.add_argument(
        "--separate-critic-backbone",
        action="store_true",
        help="Train an independent PPO critic backbone on the FSDP trainer ranks.",
    )
    parser.add_argument(
        "--ppo-gae-mode",
        choices=("jit", "rollout"),
        default="jit",
        help=(
            "jit computes GAE in the trainer. rollout reuses generation hidden "
            "states for values, freezes GAE and returns before replay, and overrides "
            "--ppo-advantage-normalization to optimizer_window (no EMA)."
        ),
    )
    parser.add_argument(
        "--ppo-advantage-normalization",
        choices=("none", "optimizer_window", "ema_rms", "ema_zscore"),
        default="optimizer_window",
        help=(
            "PPO actor-advantage normalization: exact full optimizer-window "
            "moments, historical EMA RMS/Z-score moments, or none. Defaults "
            "to optimizer_window."
        ),
    )
    parser.add_argument(
        "--window-advantage",
        action="store_true",
        help=(
            "Use a no-gradient target pass and exact cross-rank advantage "
            "normalization for each trainer-side PPO optimizer window. Overrides "
            "--ppo-advantage-normalization to optimizer_window."
        ),
    )
    parser.add_argument(
        "--ppo-advantage-ema-beta",
        type=float,
        default=0.9,
        help="Per-optimizer-step decay for historical PPO advantage moments.",
    )
    parser.add_argument(
        "--ppo-advantage-min-scale",
        type=float,
        default=1e-3,
        help="Positive scale floor used by EMA PPO normalization modes.",
    )
    parser.add_argument(
        "--gae-lambda",
        type=float,
        default=0.95,
        help="Trace parameter for token TD(lambda) targets in either GAE mode.",
    )
    parser.add_argument(
        "--value-loss-coef",
        type=float,
        default=0.5,
        help=(
            "Coefficient for unclipped per-token Value MSE, reduced equally "
            "over valid PPO trajectories."
        ),
    )
    parser.add_argument(
        "--ppo-adv-norm-eps",
        type=float,
        default=1e-8,
        help="Epsilon used by PPO advantage normalization.",
    )
    parser.add_argument(
        "--clip-eps",
        type=float,
        default=0.2,
        help="PPO clipping epsilon and diagnostic outside-clip threshold.",
    )
    parser.add_argument(
        "--old-new-kl-coef",
        type=float,
        default=0.0,
        help=(
            "Coefficient for the KL(old || new) k3 penalty. PPO and GRPO "
            "reduce it equally over valid trajectories while retaining a "
            "global-token diagnostic. 0 disables the penalty while keeping "
            "KL metrics."
        ),
    )
    parser.add_argument(
        "--gipo-sigma",
        type=float,
        default=1.0,
        help="Sigma for GIPO log-Gaussian soft clipping.",
    )
    parser.add_argument(
        "--sapo-tau-pos",
        type=float,
        default=1.0,
        help="SAPO gate temperature for positive advantages.",
    )
    parser.add_argument(
        "--sapo-tau-neg",
        type=float,
        default=2.0,
        help="SAPO gate temperature for negative advantages.",
    )
    parser.add_argument(
        "--replay-capacity",
        type=int,
        default=None,
        help=(
            "Maximum number of RL samples kept in each ReplayBufferActor. "
            "Defaults to 4 * global_batch_size / fsdp_world_size in "
            "fixed-episode mode, or sequence_cap * grad_accum_steps * 4 "
            "in fixed-pack mode (an unlimited cap uses 16 for defaults)."
        ),
    )
    parser.add_argument(
        "--replay-wait-sleep-seconds",
        type=float,
        default=0.2,
        help="Seconds a trainer waits between ReplayBufferActor sample polls.",
    )
    parser.add_argument(
        "--replay-sample-timeout-seconds",
        type=float,
        default=None,
        help="Maximum seconds to wait for replay samples; 0 means wait forever.",
    )
    parser.add_argument(
        "--min-replay-size-per-rank",
        type=int,
        default=None,
        help=(
            "Minimum samples required in each trainer's replay buffer before "
            "that trainer starts sampling. Defaults to the rank episode quota "
            "capped by replay capacity in fixed-episode mode; otherwise the "
            "sequence cap (16 when unlimited)."
        ),
    )
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument(
        "--metrics-window-size",
        type=int,
        default=192,
        help="Number of recent episodes used for rollout metrics (default: 192).",
    )
    parser.add_argument(
        "--metrics-active-timeout-seconds",
        type=float,
        default=600.0,
        help="Seconds before a rollout worker is considered inactive.",
    )
    parser.add_argument(
        "--log-dir",
        default=None,
        help="TensorBoard log directory. Defaults to runs/TextWorld_FSDP/<timestamp>.",
    )
    parser.add_argument(
        "--save-checkpoint",
        action="store_true",
        help=(
            "Save a HuggingFace-format full-model checkpoint from FSDP rank 0. "
            "All FSDP ranks participate in parameter all-gather."
        ),
    )
    parser.add_argument(
        "--checkpoint-dir",
        default=None,
        help="Checkpoint root directory. Defaults to <log-dir>/checkpoints.",
    )
    parser.add_argument(
        "--checkpoint-every-sync-rounds",
        type=int,
        default=0,
        help=(
            "Save a periodic checkpoint every N completed train/sync segments. "
            "0 disables periodic saves; --save-checkpoint still saves at the end."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--fsdp-world-size", type=int, default=6)
    parser.add_argument(
        "--train-ep-size",
        type=int,
        default=1,
        help=(
            "Trainer expert-parallel degree. The PyTorch 2.11 PoC supports "
            "1 (pure FSDP) or exactly --fsdp-world-size (E-FSDP degree 1)."
        ),
    )
    parser.add_argument(
        "--fsdp-static-memory-fraction-limit",
        type=float,
        default=0.75,
        help=(
            "Maximum fraction of initially free trainer-GPU memory allowed "
            "for the estimated FP32 FSDP/AdamW static peak."
        ),
    )
    parser.add_argument("--fsdp-master-addr", default=None)
    parser.add_argument("--fsdp-master-port", type=int, default=None)
    parser.add_argument(
        "--ray-address",
        default=None,
        help="Optional Ray cluster address. Defaults to local ray.init().",
    )
    parser.add_argument(
        "--ray-temp-dir",
        default="/mnt/data/lcx4/ray_tmp",
        help=(
            "Ray temporary directory. Defaults to /mnt/data/lcx4/ray_tmp."
        ),
    )
    parser.add_argument(
        "--sync-every-optimizer-steps",
        type=int,
        default=8,
        help="Sync full policy weights after this many optimizer steps.",
    )
    parser.add_argument(
        "--weight-sync-packed-buffer-bytes",
        type=int,
        default=1024**3,
        help=(
            "Packed NCCL weight-transfer buffer size in bytes. Larger values "
            "can reduce collective overhead at the cost of higher peak GPU "
            "memory. Defaults to 1 GiB."
        ),
    )
    parser.add_argument(
        "--weight-sync-safety-bytes",
        type=int,
        default=256 * 1024**2,
        help=(
            "Additional trainer GPU-memory headroom required by the "
            "weight-sync preflight, in bytes. Defaults to 256 MiB."
        ),
    )
    parser.add_argument(
        "--infer-size",
        type=int,
        default=2,
        help="vLLM inference data-parallel size.",
    )
    parser.add_argument(
        "--infer-tp-size",
        type=int,
        default=1,
        help="vLLM inference tensor-parallel size.",
    )
    parser.add_argument(
        "--infer-max-tokens",
        type=int,
        default=16,
        help="Maximum generated tokens per TextWorld action prompt.",
    )
    parser.add_argument(
        "--infer-temperature",
        type=float,
        default=1.0,
        help="Sampling temperature for rollout generation.",
    )
    parser.add_argument(
        "--infer-top-p",
        type=float,
        default=1.0,
        help="Nucleus sampling top-p for rollout generation.",
    )
    parser.add_argument(
        "--num-rollout-workers",
        type=int,
        default=24,
        help=(
            "Number of CPU TextWorldRolloutWorkerActor instances to launch. "
            "Defaults to --fsdp-world-size."
        ),
    )
    parser.add_argument(
        "--rollout-batch-size",
        type=int,
        default=8,
        help=(
            "Maximum parallel TextWorld PPO episodes on distinct games per worker batch, "
            "allocated from a shared shuffled game queue; "
            "also the default GRPO group size."
        ),
    )
    parser.add_argument(
        "--rollout-stop-timeout",
        type=float,
        default=10.0,
        help="Seconds to wait for TextWorldRolloutWorkerActor run loops to stop cleanly.",
    )
    # vLLM 同时调度的最大 active sequence 数。
    parser.add_argument(
        "--vllm-max-num-seqs",
        type=int,
        default=128,
        help="Maximum number of sequences vLLM may schedule concurrently.",
    )
    # vLLM 每次调度迭代最多处理的 token 数。
    parser.add_argument(
        "--vllm-max-num-batched-tokens",
        type=int,
        default=8192,
        help="Maximum number of batched tokens vLLM may schedule.",
    )
    parser.add_argument(
        "--vllm-max-model-len",
        type=int,
        default=None,
        help=(
            "vLLM max_model_len override. Defaults to "
            "--tw-history-token-window."
        ),
    )
    # 可选的最大同步轮数，超过这个轮数后即使训练还没结束也停止同步，让推理继续跑下去，适合验证推理在不同版本权重下的表现差异
    parser.add_argument(
        "--max-sync-rounds",
        type=int,
        default=None,
        help="Optional maximum number of full-policy sync rounds in the demo.",
    )
    args = parser.parse_args(argv)
    if args.clip_eps <= 0:
        raise ValueError(f"--clip-eps must be > 0, got {args.clip_eps}")
    if args.old_new_kl_coef < 0:
        raise ValueError(
            "--old-new-kl-coef must be >= 0, got "
            f"{args.old_new_kl_coef}"
        )
    if args.gipo_sigma <= 0:
        raise ValueError(f"--gipo-sigma must be > 0, got {args.gipo_sigma}")
    if args.sapo_tau_pos <= 0 or args.sapo_tau_neg <= 0:
        raise ValueError(
            "--sapo-tau-pos and --sapo-tau-neg must be > 0, got "
            f"{args.sapo_tau_pos}, {args.sapo_tau_neg}"
        )
    if args.train_max_sequences_per_pack is None:
        args.train_max_sequences_per_pack = 0 if args.global_batch_size is not None else 16
    if args.global_batch_size is None:
        if args.grad_accum_steps is None:
            args.grad_accum_steps = 8
        default_rank_batch_size = (args.train_max_sequences_per_pack or 16) * args.grad_accum_steps
    else:
        default_rank_batch_size = max(1, args.global_batch_size // max(args.fsdp_world_size, 1))
    if args.replay_capacity is None:
        args.replay_capacity = default_rank_batch_size * 4
    if args.train_pack_candidate_pool_size is None:
        args.train_pack_candidate_pool_size = (
            (args.train_max_sequences_per_pack or 16) * 4
        )
    if args.replay_sample_timeout_seconds is None:
        args.replay_sample_timeout_seconds = 0.0
    if args.min_replay_size_per_rank is None:
        args.min_replay_size_per_rank = (
            min(default_rank_batch_size, args.replay_capacity)
            if args.global_batch_size is not None
            else (args.train_max_sequences_per_pack or 16)
        )
    if args.num_rollout_workers is None:
        args.num_rollout_workers = args.fsdp_world_size
    if args.grpo_group_size is None:
        args.grpo_group_size = args.rollout_batch_size
    if args.vllm_max_model_len is None:
        args.vllm_max_model_len = args.tw_history_token_window
    if args.window_advantage:
        if args.rl_algorithm != "ppo" or args.ppo_gae_mode != "jit":
            parser.error("--window-advantage requires PPO with --ppo-gae-mode jit")
        args.ppo_advantage_normalization = "optimizer_window"
    if args.ppo_gae_mode == "rollout":
        args.ppo_advantage_normalization = "optimizer_window"
    if args.log_dir is None:
        timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        args.log_dir = os.path.join("runs", "TextWorld_FSDP", timestamp)
    if args.checkpoint_dir is None:
        args.checkpoint_dir = os.path.join(args.log_dir, "checkpoints")
    return args


def validate_args(args: argparse.Namespace) -> None:
    pick_dtype(args.dtype)
    if getattr(args, "separate_critic_backbone", False):
        if args.rl_algorithm != "ppo" or args.ppo_gae_mode != "jit":
            raise ValueError(
                "--separate-critic-backbone requires PPO with trainer-side JIT GAE. "
                "The inference worker receives actor weights only."
            )
    early_stop_kl = getattr(args, "early_stop_kl", 0.0)
    if not math.isfinite(early_stop_kl) or early_stop_kl < 0:
        raise ValueError("--early-stop-kl must be finite and nonnegative (0 disables it)")
    token_filter_kl_threshold = getattr(args, "token_filter_kl_threshold", 0.01)
    if not math.isfinite(token_filter_kl_threshold) or token_filter_kl_threshold < 0:
        raise ValueError("--token-filter-kl-threshold must be finite and nonnegative")
    if early_stop_kl > 0 and args.rl_algorithm != "ppo":
        raise ValueError("--early-stop-kl currently supports --rl-algorithm ppo only")
    if getattr(args, "token_level_filter", False) and args.rl_algorithm != "ppo":
        raise ValueError("--token-level-filter requires --rl-algorithm ppo")
    if args.ppo_gae_mode == "rollout":
        if args.rl_algorithm != "ppo":
            raise ValueError("--ppo-gae-mode rollout requires --rl-algorithm ppo.")
        if args.ppo_advantage_normalization != "optimizer_window":
            raise ValueError("Rollout GAE requires optimizer_window normalization.")
    if args.tw_game_limit is not None and args.tw_game_limit < 1:
        raise ValueError("--tw-game-limit must be >= 1 when set")
    if args.tw_max_episode_steps < 1:
        raise ValueError("--tw-max-episode-steps must be >= 1")
    if args.tw_history_token_window < 1:
        raise ValueError("--tw-history-token-window must be >= 1")
    if args.gae_gamma < 0:
        raise ValueError("--gae-gamma must be >= 0")
    if getattr(args, "pbrs_reward", False):
        if args.rl_algorithm != "ppo":
            raise ValueError("--pbrs-reward requires --rl-algorithm ppo")
        if not 0.0 < args.gae_gamma <= 1.0:
            raise ValueError("--pbrs-reward requires --gae-gamma in (0, 1]")
    pbrs_reward_scale = getattr(args, "pbrs_reward_scale", 1.0)
    if not math.isfinite(pbrs_reward_scale) or pbrs_reward_scale < 0:
        raise ValueError("--pbrs-reward-scale must be finite and nonnegative")
    if not 0.0 <= args.gae_lambda <= 1.0:
        raise ValueError("--gae-lambda must be in [0, 1]")
    if args.value_loss_coef < 0:
        raise ValueError("--value-loss-coef must be >= 0")
    if args.max_length < args.tw_history_token_window:
        raise ValueError(
            "--max-length must be >= --tw-history-token-window when "
            "TextWorld token-window transcript mode is enabled"
        )
    load_textworld_game_files(args)
    global_batch_size = getattr(args, "global_batch_size", None)
    if global_batch_size is not None:
        if global_batch_size < 1:
            raise ValueError("--global-batch-size must be >= 1")
        if args.fsdp_world_size < 1 or global_batch_size % args.fsdp_world_size != 0:
            raise ValueError("--global-batch-size must be divisible by --fsdp-world-size")
        if args.grad_accum_steps is not None:
            raise ValueError("--global-batch-size and --grad-accum-steps are mutually exclusive")
    elif args.grad_accum_steps is None or args.grad_accum_steps < 1:
        raise ValueError("--grad-accum-steps must be >= 1 in fixed-pack mode")
    if args.max_steps < 1:
        raise ValueError("--max-steps must be >= 1")
    if args.stop_after_steps < 0:
        raise ValueError("--stop-after-steps must be >= 0")
    if args.learning_rate < 0:
        raise ValueError("--learning-rate must be >= 0")
    if args.lr_warmup_steps < 0:
        raise ValueError("--lr-warmup-steps must be >= 0")
    if args.train_max_sequences_per_pack < 0:
        raise ValueError("--train-max-sequences-per-pack must be >= 0 (0 means token-budget only)")
    if args.train_pack_candidate_pool_size < 1:
        raise ValueError("--train-pack-candidate-pool-size must be >= 1")
    if args.train_token_budget < args.max_length:
        raise ValueError(
            "--train-token-budget must be >= --max-length; "
            f"got {args.train_token_budget} < {args.max_length}"
        )
    if args.replay_capacity < 1:
        raise ValueError("--replay-capacity must be >= 1")
    if args.min_replay_size_per_rank < 1:
        raise ValueError("--min-replay-size-per-rank must be >= 1")
    if args.min_replay_size_per_rank > args.replay_capacity:
        raise ValueError(
            "--min-replay-size-per-rank must be <= --replay-capacity; "
            f"got {args.min_replay_size_per_rank} > {args.replay_capacity}"
        )
    if args.replay_wait_sleep_seconds <= 0:
        raise ValueError("--replay-wait-sleep-seconds must be > 0")
    if args.replay_sample_timeout_seconds < 0:
        raise ValueError("--replay-sample-timeout-seconds must be >= 0")
    if args.log_every < 1:
        raise ValueError("--log-every must be >= 1")
    if args.metrics_window_size < 1:
        raise ValueError("--metrics-window-size must be >= 1")
    if args.metrics_active_timeout_seconds <= 0:
        raise ValueError("--metrics-active-timeout-seconds must be > 0")
    if args.checkpoint_every_sync_rounds < 0:
        raise ValueError("--checkpoint-every-sync-rounds must be >= 0")
    if args.fsdp_world_size < 1:
        raise ValueError("--fsdp-world-size must be >= 1")
    if args.train_ep_size < 1:
        raise ValueError("--train-ep-size must be >= 1")
    if args.train_ep_size not in (1, args.fsdp_world_size):
        raise ValueError(
            "The EP PoC supports --train-ep-size=1 or "
            "--train-ep-size=--fsdp-world-size; got "
            f"train_ep_size={args.train_ep_size}, "
            f"fsdp_world_size={args.fsdp_world_size}"
        )
    if not 0.0 < args.fsdp_static_memory_fraction_limit <= 1.0:
        raise ValueError(
            "--fsdp-static-memory-fraction-limit must be in (0, 1]"
        )
    if not args.ray_temp_dir:
        raise ValueError("--ray-temp-dir must be non-empty")
    if args.sync_every_optimizer_steps < 1:
        raise ValueError("--sync-every-optimizer-steps must be >= 1")
    if args.weight_sync_packed_buffer_bytes < 1:
        raise ValueError("--weight-sync-packed-buffer-bytes must be >= 1")
    if args.weight_sync_safety_bytes < 0:
        raise ValueError("--weight-sync-safety-bytes must be >= 0")
    if args.infer_size < 1:
        raise ValueError("--infer-size must be >= 1")
    if args.infer_tp_size < 1:
        raise ValueError("--infer-tp-size must be >= 1")
    if args.infer_max_tokens < 1:
        raise ValueError("--infer-max-tokens must be >= 1")
    if args.infer_temperature < 0.0:
        raise ValueError("--infer-temperature must be >= 0")
    if not 0.0 < args.infer_top_p <= 1.0:
        raise ValueError("--infer-top-p must be in (0, 1]")
    if args.num_rollout_workers < args.fsdp_world_size:
        raise ValueError(
            "TextWorld training requires --num-rollout-workers >= "
            "--fsdp-world-size so every trainer replay buffer receives samples; "
            f"got num_rollout_workers={args.num_rollout_workers}, "
            f"fsdp_world_size={args.fsdp_world_size}"
        )
    if args.rollout_batch_size < 1:
        raise ValueError("--rollout-batch-size must be >= 1")
    if args.grpo_group_size < 1:
        raise ValueError("--grpo-group-size must be >= 1")
    if args.grpo_adv_eps <= 0:
        raise ValueError("--grpo-adv-eps must be > 0")
    if args.ppo_adv_norm_eps <= 0:
        raise ValueError("--ppo-adv-norm-eps must be > 0")
    if not 0.0 <= args.ppo_advantage_ema_beta < 1.0:
        raise ValueError("--ppo-advantage-ema-beta must be in [0, 1)")
    if args.ppo_advantage_min_scale <= 0.0:
        raise ValueError("--ppo-advantage-min-scale must be > 0")
    if args.tw_lost_penalty < 0:
        raise ValueError("--tw-lost-penalty must be >= 0")
    if args.tw_invalid_action_penalty < 0:
        raise ValueError("--tw-invalid-action-penalty must be >= 0")
    if args.rollout_stop_timeout <= 0:
        raise ValueError("--rollout-stop-timeout must be > 0")
    if args.vllm_max_num_seqs < 1:
        raise ValueError("--vllm-max-num-seqs must be >= 1")
    if args.vllm_max_num_batched_tokens < 1:
        raise ValueError("--vllm-max-num-batched-tokens must be >= 1")
    if args.vllm_max_model_len < args.tw_history_token_window:
        raise ValueError(
            "--vllm-max-model-len must be >= --tw-history-token-window; "
            f"got {args.vllm_max_model_len} < {args.tw_history_token_window}"
        )
    if args.max_sync_rounds is not None and args.max_sync_rounds < 0:
        raise ValueError("--max-sync-rounds must be >= 0 when set")


def main() -> None:
    args = parse_args()
    validate_args(args)
    asyncio.run(run_textworld_train(args))


if __name__ == "__main__":
    # Ray serializes classes defined by __main__ by value. Re-import this file
    # through its canonical package name so remote workers are referenced as
    # accerl_agent.agent_textworld.FSDPTrainWorker instead.
    from accerl_agent.agent_textworld import main as canonical_main

    canonical_main()
