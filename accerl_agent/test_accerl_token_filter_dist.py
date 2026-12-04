"""Gloo coverage of rank-local masks and global PPO-window safety decisions."""

import copy
from dataclasses import replace
from datetime import timedelta
import math
import os
from pathlib import Path
import tempfile
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _worker(rank, store):
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    dist.init_process_group(
        "gloo", init_method=f"file://{store}", rank=rank, world_size=3,
        timeout=timedelta(seconds=60),
    )
    try:
        from accerl_agent.test_accerl_token_filter import AcceRLTokenFilterTests
        from accerl_agent import test_rollout_gae as fixtures

        fixture = AcceRLTokenFilterTests()
        worker = fixture.worker(clip_mode="gipo", threshold=1e-9)
        worker.rank = rank
        worker.fsdp_world_size = 3
        worker.loss_pg = dist.group.WORLD
        worker.args.old_new_kl_coef = 0.7
        packs = fixture.packs(bad=False)
        current_logprob = worker.logprob.detach().item()
        if rank == 1:
            packs[1].batch["response_logprobs"].fill_(current_logprob - 1.0)
        worker._prepare_varlen_optimizer_window = lambda version: packs
        local_gradients = []
        original_commit = worker._finalize_optimizer_step.side_effect

        def commit():
            local_gradients.append(torch.stack((worker.logprob.grad, worker.value.grad)))
            return original_commit()

        worker._finalize_optimizer_step.side_effect = commit
        result = worker._run_ppo_optimizer_step(2)
        assert result["early_stop"] == result["optimizer_step_skipped"] == 0
        assert result["token_filter/action_tokens"] == 27
        assert result["token_filter/kept_tokens"] == 24
        assert result["token_filter/masked_tokens"] == 3
        assert result["raw_kl_token_count"] == 27
        assert result["raw_kl_nonfinite_tokens"] == 0
        safe_delta = current_logprob - packs[0].batch["response_logprobs"][0].item()
        expected_k2 = (24 * 0.5 * safe_delta ** 2 + 3 * 0.5) / 27
        expected_k3 = (24 * (math.expm1(safe_delta) - safe_delta) + 3 * (math.expm1(1) - 1)) / 27
        assert math.isclose(result["raw_k2_kl"], expected_k2, rel_tol=1e-6)
        assert result["raw_k2_kl"] == result["k2_kl"]
        assert math.isclose(result["raw_k3_kl"], expected_k3, rel_tol=1e-6)
        assert math.isclose(result["kl_trajectory_mean"], expected_k3, rel_tol=1e-6)
        assert result["global_valid_trajectory_count"] == 9
        assert result["global_pack_count"] == 9
        assert worker.optimizer_step == 1 and worker.train_micro_step == 3
        assert worker._ppo_early_stop_state is worker._ppo_token_filter_state is None
        gathered = [torch.zeros(2) for _ in range(3)]
        dist.all_gather(gathered, local_gradients[0])
        # The rejected pack has zero policy gradient but retains its raw K3
        # gradient. Every rank still trains the critic on all three packs.
        assert gathered[0][0].abs() > 0
        torch.testing.assert_close(
            gathered[1][0], gathered[0][0] * (2 / 3) + 0.7 * math.expm1(1) / 9,
        )
        torch.testing.assert_close(gathered[1][1], gathered[0][1])
        torch.testing.assert_close(gathered[2], gathered[0])

        worker = fixture.worker()
        worker.rank = rank
        worker.fsdp_world_size = 3
        worker.loss_pg = dist.group.WORLD
        packs = fixture.packs(bad=False)
        if rank == 1:
            packs[1].batch["response_logprobs"][1] = float("nan")
        worker._prepare_varlen_optimizer_window = lambda version: packs
        parameters = [worker.logprob.detach().clone(), worker.value.detach().clone()]
        adam = copy.deepcopy(worker.optimizer.state_dict())
        result = worker._run_ppo_optimizer_step(2)
        assert result["early_stop"] == 0 and result["optimizer_step_skipped"] == 1
        assert result["token_filter/nonfinite_tokens"] == 1
        assert result["raw_kl_token_count"] == 27
        assert result["raw_kl_nonfinite_tokens"] == 1
        assert math.isinf(result["raw_k2_kl"]) and math.isinf(result["raw_k3_kl"])
        assert worker.optimizer_step == 0 and worker.train_micro_step == 3
        assert worker._finalize_optimizer_step.call_count == worker.scheduler.step.call_count == 0
        assert worker._ppo_early_stop_state is worker._ppo_token_filter_state is None
        for parameter, initial in zip((worker.logprob, worker.value), parameters):
            assert torch.equal(parameter, initial) and parameter.grad is None
        current = worker.optimizer.state_dict()
        assert current["param_groups"] == adam["param_groups"]
        for key, values in adam["state"].items():
            assert all(torch.equal(current["state"][key][name], value) for name, value in values.items())
        worker._prepare_varlen_optimizer_window = lambda version: fixture.packs(bad=False)
        result = worker._run_ppo_optimizer_step(2)
        assert result["optimizer_step_skipped"] == result["token_filter/nonfinite_tokens"] == 0
        assert result["token_filter/kept_tokens"] == 27
        assert result["token_filter/masked_tokens"] == 0
        assert result["raw_kl_token_count"] == 27
        assert result["raw_kl_nonfinite_tokens"] == 0
        assert math.isfinite(result["raw_k2_kl"]) and math.isfinite(result["raw_k3_kl"])
        assert worker.optimizer_step == 1 and worker.train_micro_step == 6

        # Finite logprobs may still overflow the differentiable FP32 raw K3.
        # A single remote invalid loss must discard the complete joint window.
        worker = fixture.worker()
        worker.rank = rank
        worker.fsdp_world_size = 3
        worker.loss_pg = dist.group.WORLD
        worker.args.old_new_kl_coef = 0.7
        packs = fixture.packs(bad=False)
        if rank == 1:
            packs[1].batch["response_logprobs"].fill_(worker.logprob.detach().item() - 100.0)
        worker._prepare_varlen_optimizer_window = lambda version: packs
        parameters = [worker.logprob.detach().clone(), worker.value.detach().clone()]
        adam = copy.deepcopy(worker.optimizer.state_dict())
        ema = worker.ppo_adv_ema_mean, worker.ppo_adv_ema_variance
        result = worker._run_ppo_optimizer_step(2)
        assert result["early_stop"] == 0 and result["optimizer_step_skipped"] == 1
        assert result["token_filter/nonfinite_tokens"] == 0
        assert result["token_filter/invalid_microbatches"] == 1
        assert result["token_filter/kept_tokens"] == 24
        assert result["raw_kl_token_count"] == 27
        assert result["raw_kl_nonfinite_tokens"] == 0
        assert result["raw_k2_kl"] > 100
        assert math.isfinite(result["raw_k3_kl"]) and result["raw_k3_kl"] > 1e40
        assert worker.optimizer_step == 0 and worker.train_micro_step == 3
        assert worker._finalize_optimizer_step.call_count == worker.scheduler.step.call_count == 0
        assert (worker.ppo_adv_ema_mean, worker.ppo_adv_ema_variance) == ema
        for parameter, initial in zip((worker.logprob, worker.value), parameters):
            assert torch.equal(parameter, initial) and parameter.grad is None
        current = worker.optimizer.state_dict()
        assert current["param_groups"] == adam["param_groups"]
        for key, values in adam["state"].items():
            assert all(torch.equal(current["state"][key][name], value) for name, value in values.items())

        # Policy masking alone cannot discard a valid window that still has
        # an active raw KL objective, even with the critic coefficient at zero.
        worker = fixture.worker()
        worker.rank = rank
        worker.fsdp_world_size = 3
        worker.loss_pg = dist.group.WORLD
        worker.args.old_new_kl_coef = 0.7
        worker.args.value_loss_coef = 0
        current_logprob = worker.logprob.detach().item()
        source = replace(fixtures.sample(), response_logprobs=(current_logprob - 1.0,) * 3)
        worker._prepare_varlen_optimizer_window = lambda version: [fixtures.pack([source])] * 3
        local_gradients = []
        original_commit = worker._finalize_optimizer_step.side_effect
        worker._finalize_optimizer_step.side_effect = commit
        result = worker._run_ppo_optimizer_step(2)
        assert result["early_stop"] == result["optimizer_step_skipped"] == 0
        assert result["token_filter/kept_tokens"] == 0
        assert result["token_filter/masked_tokens"] == 27
        assert result["global_ppo_stats"]["policy_trajectory_sum"] == 0
        assert math.isclose(result["kl_trajectory_mean"], math.expm1(1) - 1, rel_tol=1e-6)
        torch.testing.assert_close(local_gradients[0][0], torch.tensor(0.7 * math.expm1(1) / 3))
        torch.testing.assert_close(local_gradients[0][1], torch.tensor(0.0))
        assert worker.optimizer_step == 1 and worker.train_micro_step == 3
    finally:
        dist.destroy_process_group()


class AcceRLTokenFilterDistributedTests(unittest.TestCase):
    def test_local_policy_mask_retains_raw_kl_and_global_invalid_window_discard(self):
        with tempfile.TemporaryDirectory(prefix="accerl-token-filter-gloo-") as directory:
            mp.spawn(_worker, args=(str(Path(directory) / "store"),), nprocs=3, join=True)


if __name__ == "__main__":
    unittest.main()
