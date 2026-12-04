"""Raw response-token K2/K3 use one token population and one denominator."""

import math
import unittest
from unittest import mock

import torch

from accerl_agent import ppo_early_stop as guard


class RawTokenKLTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(guard.dist, "is_initialized", return_value=False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_tail_tokens_remain_in_both_estimates_despite_filter_rejection(self):
        delta = torch.tensor([0.05, -3.0, 1.0], dtype=torch.float64)
        token_filter = guard.K2TokenFilterState()
        keep = token_filter.observe(delta, torch.zeros_like(delta))
        self.assertEqual(keep.tolist(), [True, False, False])
        monitor = guard.RawTokenKLState()
        monitor.observe(delta)
        result = monitor.finalize()
        self.assertAlmostEqual(result["raw_k2_kl"], sum(0.5 * x * x for x in delta.tolist()) / 3)
        self.assertAlmostEqual(result["raw_k3_kl"], sum(math.expm1(x) - x for x in delta.tolist()) / 3)
        self.assertEqual(result["raw_kl_token_count"], 3)
        self.assertEqual(result["raw_kl_nonfinite_tokens"], 0)

    def test_unequal_pack_sizes_weight_tokens_instead_of_pack_means(self):
        monitor = guard.RawTokenKLState()
        monitor.observe(torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64))
        monitor.observe(torch.tensor([1.0], dtype=torch.float64))
        result = monitor.finalize()
        self.assertEqual(result["raw_k2_kl"], 0.125)
        self.assertAlmostEqual(result["raw_k3_kl"], (math.e - 2) / 4)
        self.assertEqual(result["raw_kl_token_count"], 4)

    def test_one_final_reduction_weights_unequal_rank_token_counts(self):
        monitor = guard.RawTokenKLState()
        process_group = object()

        def reduce(stats, *, op, group):
            self.assertIs(group, process_group)
            self.assertEqual(op, guard.dist.ReduceOp.SUM)
            torch.testing.assert_close(stats, torch.tensor([0.0, 0.0, 3.0, 0.0], dtype=torch.float64))
            stats.add_(torch.tensor([0.5, math.e - 2, 1.0, 0.0], dtype=torch.float64))

        with mock.patch.object(guard.dist, "is_initialized", return_value=True), \
                mock.patch.object(guard.dist, "all_reduce", side_effect=reduce) as collective:
            monitor.observe(torch.tensor([0.0, 0.0], dtype=torch.float64))
            monitor.observe(torch.tensor([0.0], dtype=torch.float64))
            collective.assert_not_called()
            result = monitor.finalize(group=process_group)
            collective.assert_called_once()
        self.assertEqual(result["raw_k2_kl"], 0.125)
        self.assertAlmostEqual(result["raw_k3_kl"], (math.e - 2) / 4)
        self.assertEqual(result["raw_kl_token_count"], 4)

    def test_monitoring_is_detached_and_does_not_modify_raw_input(self):
        delta = torch.tensor([0.1, -0.2], requires_grad=True)
        original = delta.detach().clone()
        monitor = guard.RawTokenKLState()
        monitor.observe(delta)
        monitor.finalize()
        self.assertFalse(monitor.stats.requires_grad)
        self.assertEqual(monitor.stats.dtype, torch.float64)
        self.assertIsNone(delta.grad)
        torch.testing.assert_close(delta.detach(), original)
        delta.square().sum().backward()
        torch.testing.assert_close(delta.grad, 2 * original)

    def test_expm1_retains_small_logratio_second_order_term(self):
        delta = torch.tensor([1e-8, -1e-8], dtype=torch.float64)
        monitor = guard.RawTokenKLState()
        monitor.observe(delta)
        result = monitor.finalize()
        self.assertAlmostEqual(result["raw_k2_kl"], 5e-17, delta=1e-24)
        self.assertAlmostEqual(result["raw_k3_kl"], 5e-17, delta=1e-24)

    def test_nonfinite_tokens_are_counted_and_reported_in_both_estimates(self):
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad):
                monitor = guard.RawTokenKLState()
                monitor.observe(torch.tensor([0.1, bad], dtype=torch.float64))
                result = monitor.finalize()
                self.assertEqual(result["raw_kl_token_count"], 2)
                self.assertEqual(result["raw_kl_nonfinite_tokens"], 1)
                self.assertTrue(math.isinf(result["raw_k2_kl"]))
                self.assertTrue(math.isinf(result["raw_k3_kl"]))

    def test_finite_exponential_overflow_is_visible_without_poisoning_gradients(self):
        delta = torch.tensor([1000.0], requires_grad=True)
        monitor = guard.RawTokenKLState()
        monitor.observe(delta)
        result = monitor.finalize()
        self.assertEqual(result["raw_k2_kl"], 500000)
        self.assertTrue(math.isinf(result["raw_k3_kl"]))
        self.assertEqual(result["raw_kl_nonfinite_tokens"], 0)
        safe_loss = torch.where(delta < 1, delta, 0.0).sum()
        safe_loss.backward()
        torch.testing.assert_close(delta.grad, torch.zeros_like(delta))

    def test_empty_local_tokens_can_be_finalized_but_unobserved_state_cannot(self):
        monitor = guard.RawTokenKLState()
        with self.assertRaisesRegex(RuntimeError, "observed microbatch"):
            monitor.finalize()
        monitor.observe(torch.empty(0, dtype=torch.float64))
        self.assertEqual(monitor.finalize(), {
            "raw_k2_kl": 0.0,
            "raw_k3_kl": 0.0,
            "raw_kl_token_count": 0,
            "raw_kl_nonfinite_tokens": 0,
        })


if __name__ == "__main__":
    unittest.main()
