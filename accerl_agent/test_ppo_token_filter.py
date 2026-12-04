"""CPU tests for local token K2 masks and window-level DP statistics."""

import math
import unittest
from unittest import mock

import torch

from accerl_agent import ppo_early_stop as guard


class K2TokenFilterTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(guard.dist, "is_initialized", return_value=False)
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def observe_delta(state, delta, mask=None):
        new = torch.tensor(delta, dtype=torch.float64)
        return state.observe(new, torch.zeros_like(new), mask)

    def test_default_threshold_filters_tokens_without_latching_later_packs(self):
        state = guard.K2TokenFilterState()
        self.assertEqual(state.threshold, 0.01)
        keep = self.observe_delta(state, [0.0, 0.1, 0.3])
        self.assertEqual(keep.tolist(), [True, True, False])
        self.assertEqual(self.observe_delta(state, [1.0]).tolist(), [False])
        self.assertEqual(self.observe_delta(state, [0.1]).tolist(), [True])
        metrics = state.finalize()
        self.assertEqual(metrics["token_filter/action_tokens"], 5)
        self.assertEqual(metrics["token_filter/kept_tokens"], 3)
        self.assertEqual(metrics["token_filter/masked_tokens"], 2)
        self.assertEqual(metrics["token_filter/masked_fraction"], 2 / 5)
        self.assertAlmostEqual(metrics["k2_kl"], (0.005 + 0.045 + 0.5 + 0.005) / 5)
        self.assertEqual(metrics["token_filter/k2_kl"], metrics["k2_kl"])
        self.assertAlmostEqual(metrics["token_filter/kept_k2_kl"], 0.01 / 3)

    def test_threshold_equality_is_retained(self):
        state = guard.K2TokenFilterState(0.5)
        self.assertEqual(self.observe_delta(state, [1.0, 1.1]).tolist(), [True, False])

    def test_non_action_positions_do_not_affect_counts_or_nonfinite_monitoring(self):
        state = guard.K2TokenFilterState()
        keep = self.observe_delta(
            state, [math.nan, math.inf, 10.0, 0.1], torch.tensor([0, 0, 0, 1]),
        )
        self.assertEqual(keep.tolist(), [False, False, False, True])
        metrics = state.finalize()
        self.assertEqual(metrics["token_filter/action_tokens"], 1)
        self.assertEqual(metrics["token_filter/nonfinite_tokens"], 0)
        self.assertAlmostEqual(metrics["k2_kl"], 0.005)

    def test_nonfinite_action_ratios_are_masked_and_report_unsafe_window(self):
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value):
                state = guard.K2TokenFilterState()
                keep = self.observe_delta(state, [value, 0.1])
                self.assertEqual(keep.tolist(), [False, True])
                metrics = state.finalize()
                self.assertEqual(state.nonfinite_tokens, 1)
                self.assertEqual(metrics["token_filter/nonfinite_tokens"], 1)
                self.assertTrue(math.isinf(metrics["k2_kl"]))
                self.assertAlmostEqual(metrics["token_filter/kept_k2_kl"], 0.005)

    def test_empty_or_fully_masked_local_inputs_have_finite_empty_metrics(self):
        for values, mask in (([], None), ([0.0], torch.tensor([False]))):
            with self.subTest(values=values):
                state = guard.K2TokenFilterState()
                keep = self.observe_delta(state, values, mask)
                self.assertFalse(keep.any())
                metrics = state.finalize()
                self.assertEqual(metrics["token_filter/action_tokens"], 0)
                self.assertEqual(metrics["token_filter/kept_tokens"], 0)
                self.assertEqual(metrics["k2_kl"], 0)
                self.assertEqual(metrics["token_filter/kept_k2_kl"], 0)
                self.assertEqual(metrics["token_filter/masked_fraction"], 0)

    def test_finite_float32_extremes_use_float64_statistics_without_gradients(self):
        state = guard.K2TokenFilterState()
        maximum = torch.finfo(torch.float32).max
        new = torch.tensor([maximum], requires_grad=True)
        old = torch.tensor([-maximum], requires_grad=True)
        keep = state.observe(new, old)
        self.assertEqual(keep.tolist(), [False])
        self.assertFalse(keep.requires_grad)
        self.assertFalse(state.stats.requires_grad)
        self.assertIsNone(new.grad)
        self.assertIsNone(old.grad)
        metrics = state.finalize()
        self.assertTrue(math.isclose(metrics["k2_kl"], 0.5 * (2 * maximum) ** 2))
        self.assertEqual(metrics["token_filter/nonfinite_tokens"], 0)

    def test_masks_are_local_and_only_final_statistics_are_dp_reduced(self):
        state = guard.K2TokenFilterState()
        group = object()

        def reduce(stats, *, op, group):
            self.assertIs(group, process_group)
            self.assertEqual(op, guard.dist.ReduceOp.SUM)
            self.assertEqual(stats.dtype, torch.float64)
            torch.testing.assert_close(stats, torch.tensor([0.505, 3, 2, 0, 0.005, 0], dtype=torch.float64))
            # A remote rank retains three tokens and rejects two, with one
            # nonfinite ratio and one invalid model/loss input among them.
            stats.add_(torch.tensor([0.26, 5, 3, 1, 0.01, 1], dtype=torch.float64))

        process_group = group
        with mock.patch.object(guard.dist, "is_initialized", return_value=True), \
                mock.patch.object(guard.dist, "all_reduce", side_effect=reduce) as collective:
            self.assertEqual(self.observe_delta(state, [0.1, 1.0]).tolist(), [True, False])
            self.assertEqual(self.observe_delta(state, [0.0]).tolist(), [True])
            collective.assert_not_called()
            metrics = state.finalize(group=group)
            collective.assert_called_once()
        self.assertEqual(metrics["token_filter/action_tokens"], 8)
        self.assertEqual(state.kept_tokens, 5)
        self.assertEqual(state.nonfinite_tokens, 1)
        self.assertEqual(state.invalid_microbatches, 1)
        self.assertEqual(metrics["token_filter/masked_fraction"], 3 / 8)
        self.assertAlmostEqual(metrics["token_filter/kept_k2_kl"], 0.015 / 5)
        self.assertTrue(math.isinf(metrics["k2_kl"]))

    def test_global_mean_weights_tokens_not_rank_means(self):
        def reduce(stats, **kwargs):
            stats.add_(torch.tensor([0.5, 1, 0, 0, 0, 0], dtype=torch.float64))

        state = guard.K2TokenFilterState()
        self.observe_delta(state, [0.0, 0.0, 0.0])
        with mock.patch.object(guard.dist, "is_initialized", return_value=True), \
                mock.patch.object(guard.dist, "all_reduce", side_effect=reduce):
            metrics = state.finalize()
        self.assertEqual(metrics["k2_kl"], 0.125)
        self.assertEqual(metrics["token_filter/kept_tokens"], 3)

    def test_invalidation_is_separate_from_k2_and_finalize_preserves_local_stats(self):
        state = guard.K2TokenFilterState()
        self.observe_delta(state, [0.0])
        state.invalidate()
        metrics = state.finalize()
        self.assertEqual(metrics["token_filter/nonfinite_tokens"], 0)
        self.assertEqual(metrics["token_filter/invalid_microbatches"], 1)
        self.assertEqual(metrics["k2_kl"], 0)
        self.assertEqual(state.finalize(), metrics)

    def test_invalid_shapes_thresholds_and_unobserved_finalization_are_rejected(self):
        for threshold in (-1.0, math.nan, math.inf):
            with self.subTest(threshold=threshold):
                with self.assertRaisesRegex(ValueError, "finite and nonnegative"):
                    guard.K2TokenFilterState(threshold)
        state = guard.K2TokenFilterState()
        for old, mask in ((torch.zeros(1), None), (torch.zeros(2), torch.ones(1))):
            with self.assertRaisesRegex(ValueError, "same shape"):
                state.observe(torch.zeros(2), old, mask)
        with self.assertRaisesRegex(RuntimeError, "observed microbatch"):
            state.finalize()
        with self.assertRaisesRegex(RuntimeError, "observed microbatch"):
            state.invalidate()


if __name__ == "__main__":
    unittest.main()
