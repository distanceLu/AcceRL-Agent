"""Bounded-workspace AdamW on the local FP32 shards of two FSDP networks."""

import torch
from torch.optim.adamw import adamw


# Limit each staging buffer to 32 MiB unless a parameter row is larger.
CHUNK_NUMEL = 8 * 1024**2


def local_shard(tensor):
    return tensor.to_local() if hasattr(tensor, "to_local") else tensor


def _row_numel(shard):
    return shard.numel() // shard.size(0) if shard.ndim and shard.size(0) else 1


def plan_moment_offload(parameters, gpu_limit, fsdp_workspace):
    """Fit parameters, gradients and moments within the rank's static budget.

    Caller supplies critic parameters first. Keep small tensors in device memory
    where possible to avoid many short host transfers.
    """
    shards = [(p, local_shard(p)) for p in parameters]
    shard_bytes = sum(shard.numel() * shard.element_size() for _, shard in shards)
    chunk_bytes = max(
        min(shard.numel(), max(CHUNK_NUMEL, _row_numel(shard))) * shard.element_size()
        for _, shard in shards
    )
    # Two staged FP32 moments plus the two intermediates in torch AdamW's
    # sqrt/div. Include communication workspace independently for headroom.
    workspace = fsdp_workspace + 4 * chunk_bytes
    minimum = 2 * shard_bytes + workspace
    device_bytes = 4 * shard_bytes + workspace
    offload = set()
    for param, shard in shards:
        if device_bytes <= gpu_limit:
            break
        if shard.numel():
            offload.add(param)
            device_bytes -= 2 * shard.numel() * shard.element_size()
    return offload, device_bytes, minimum, 4 * shard_bytes + workspace - device_bytes


class ShardAdamW(torch.optim.Optimizer):
    """Apply native AdamW to local shards with selected moments stored on CPU.

    FSDP reduces and shards gradients before step(). Offloaded moments have the
    same local shape as their corresponding parameter. Only one pair of slices
    travels to the parameter device at a time.
    """

    def __init__(self, groups, offload, *, weight_decay):
        super().__init__(groups, dict(weight_decay=weight_decay))
        self.offload = offload

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for param in group["params"]:
                if param.grad is None:
                    continue
                shard = local_shard(param)
                grad = local_shard(param.grad)
                if shard.numel() == 0:
                    continue
                state = self.state[param]
                if not state:
                    device = "cpu" if param in self.offload else shard.device
                    state["step"] = torch.zeros((), device="cpu", dtype=torch.float32)
                    for name in ("exp_avg", "exp_avg_sq"):
                        state[name] = torch.zeros_like(shard, device=device)
                # Slicing by rows preserves noncontiguous parameter/gradient views.
                shard_rows = shard if shard.ndim else shard.view(1)
                rows_per_chunk = max(1, CHUNK_NUMEL // _row_numel(shard_rows))
                for start in range(0, len(shard_rows), rows_per_chunk):
                    rows = slice(start, start + rows_per_chunk)
                    _update_slice(
                        shard_rows[rows], grad.reshape_as(shard_rows)[rows],
                        state["exp_avg"].reshape_as(shard_rows)[rows],
                        state["exp_avg_sq"].reshape_as(shard_rows)[rows],
                        state["step"], group["lr"], group["weight_decay"],
                    )
                state["step"].add_(1)


def _update_slice(param, grad, first, second, previous_step, lr, weight_decay):
    device_first = first.to(param.device)
    device_second = second.to(param.device)
    adamw(
        [param], [grad], [device_first], [device_second], [], [previous_step.clone()],
        foreach=False, fused=False, amsgrad=False, beta1=0.9, beta2=0.999,
        lr=lr, weight_decay=weight_decay, eps=1e-8, maximize=False,
    )
    if first.device != param.device:
        first.copy_(device_first)
        second.copy_(device_second)
