import unittest
from unittest.mock import patch

import torch

from accerl_agent.sharded_adamw import ShardAdamW, plan_moment_offload


class ShardAdamWTests(unittest.TestCase):
    def test_chunked_updates_match_native_adamw_including_skipped_parameters(self):
        torch.manual_seed(7)
        params = [torch.nn.Parameter(torch.randn(8, 5).t()), torch.nn.Parameter(torch.randn(()))]
        baseline = [torch.nn.Parameter(p.detach().clone()) for p in params]
        native = torch.optim.AdamW(baseline, lr=0.001, weight_decay=0.03, foreach=False)
        opt = ShardAdamW([{"params": params, "lr": 0.001}], {params[0]}, weight_decay=0.03)
        with patch("accerl_agent.sharded_adamw.CHUNK_NUMEL", 9):
            for i in range(3):
                opt.param_groups[0]["lr"] = native.param_groups[0]["lr"] = (i + 1) * 0.001
                for p, ref in zip(params, baseline):
                    grad = torch.randn_like(p) if i != 1 or p.ndim else None
                    p.grad = ref.grad = grad
                opt.step()
                native.step()
                for p, ref in zip(params, baseline):
                    torch.testing.assert_close(p, ref, rtol=0, atol=0)
                    for name in ("step", "exp_avg", "exp_avg_sq"):
                        torch.testing.assert_close(opt.state[p][name], native.state[ref][name])

    def test_plan_offloads_only_needed_local_moments(self):
        first, second = torch.zeros(32), torch.zeros(16)
        _, all_gpu, minimum, _ = plan_moment_offload([first, second], 10_000, 64)
        selected, planned, _, host = plan_moment_offload([first, second], all_gpu - 128, 64)
        self.assertEqual(selected, {first})
        self.assertEqual(all_gpu - planned, host)
        self.assertEqual(host, 2 * first.numel() * first.element_size())
        selected, planned, _, _ = plan_moment_offload([first, second], minimum - 1, 64)
        self.assertEqual(selected, {first, second})
        self.assertEqual(planned, minimum)
