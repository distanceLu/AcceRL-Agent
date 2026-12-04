"""CPU coverage of raw KL monitoring through the production PPO coordinator."""

import contextlib
from dataclasses import replace
import io
import math
import os
import unittest
from unittest import mock

import torch

from accerl_agent import agent_textworld as agent
from accerl_agent import ppo_early_stop as monitoring
from accerl_agent import test_accerl_early_stop as early_fixtures
from accerl_agent import test_accerl_token_filter as filter_fixtures
from accerl_agent import test_rollout_gae as fixtures


class AcceRLRawKLTests(unittest.TestCase):
    def setUp(self):
        self.fixture = early_fixtures.AcceRLEarlyStopTests()

    def test_monitor_preserves_loss_gradients_and_raw_logprobs_with_masked_tail(self):
        results = []
        for enabled in (False, True):
            worker = filter_fixtures.AcceRLTokenFilterTests().worker(clip_mode="gipo")
            worker.args.old_new_kl_coef = 0.7
            worker._ppo_token_filter_state = agent.K2TokenFilterState()
            worker._ppo_raw_kl_state = monitoring.RawTokenKLState() if enabled else None
            template = worker._forward_ppo_token_view(fixtures.pack([fixtures.sample()]).batch)
            view = replace(
                template,
                current_logprobs=torch.tensor([-.2, -.2, -.2], requires_grad=True),
                old_logprobs=torch.tensor([-.25, -2.2, -.3]),
                current_values=torch.tensor([.3, .3, .3], requires_grad=True),
            )
            before_new = view.current_logprobs.detach().clone()
            before_old = view.old_logprobs.clone()
            advantages = torch.tensor([1., -1., 2.])
            loss, stats = worker._compute_ppo_loss_from_targets_unchecked(
                view, raw_advantages=advantages, actor_advantages=advantages,
                returns=torch.tensor([1., 2., 3.]),
            )
            loss.backward()
            torch.testing.assert_close(view.current_logprobs.detach(), before_new, rtol=0, atol=0)
            torch.testing.assert_close(view.old_logprobs, before_old, rtol=0, atol=0)
            self.assertAlmostEqual(view.current_logprobs.grad[1].item(), 0.7 * math.expm1(2) / 3, places=6)
            results.append((loss.detach(), stats, view.current_logprobs.grad.clone(),
                            view.current_values.grad.clone()))
            if enabled:
                raw = worker._ppo_raw_kl_state.finalize()
                delta = before_new.double() - before_old.double()
                self.assertEqual(raw["raw_kl_token_count"], 3)
                self.assertAlmostEqual(raw["raw_k2_kl"], (delta.square() / 2).mean().item())
                self.assertAlmostEqual(raw["raw_k3_kl"], (torch.expm1(delta) - delta).mean().item())
                loss_stats = agent.PPOReductionStats.unpack(stats).to_float_dict()
                self.assertAlmostEqual(raw["raw_k3_kl"], loss_stats["kl_token_sum"] / 3, places=6)
        for actual, expected in zip(results[1], results[0]):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_all_policy_tokens_masked_keep_raw_optimization_kl(self):
        worker = filter_fixtures.AcceRLTokenFilterTests().worker()
        worker._ppo_token_filter_state = agent.K2TokenFilterState()
        worker._ppo_raw_kl_state = monitoring.RawTokenKLState()
        template = worker._forward_ppo_token_view(fixtures.pack([fixtures.sample()]).batch)
        view = replace(template, current_logprobs=torch.tensor([-.2] * 3, requires_grad=True),
                       old_logprobs=torch.tensor([-2.2] * 3))
        advantages = torch.ones(3)
        _, packed = worker._compute_ppo_loss_from_targets_unchecked(
            view, raw_advantages=advantages, actor_advantages=advantages,
            returns=torch.ones(3),
        )
        stats = agent.PPOReductionStats.unpack(packed).to_float_dict()
        self.assertEqual(stats["policy_trajectory_sum"], 0)
        self.assertGreater(stats["kl_trajectory_sum"], 4)
        raw = worker._ppo_raw_kl_state.finalize()
        self.assertGreater(raw["raw_k2_kl"], 1.9)
        self.assertGreater(raw["raw_k3_kl"], 4)
        self.assertAlmostEqual(raw["raw_k3_kl"], stats["kl_trajectory_sum"], places=6)

    def test_one_observation_per_training_pack_and_none_in_prepasses(self):
        cases = (("jit", "ema_zscore", False), ("jit", "ema_zscore", True),
                 ("jit", "optimizer_window", False), ("rollout", "optimizer_window", False))
        for mode, normalization, first_ema in cases:
            with self.subTest(mode=mode, normalization=normalization, first_ema=first_ema):
                worker = self.fixture.worker(mode, normalization, threshold=0)
                if first_ema:
                    worker.ppo_adv_ema_mean = worker.ppo_adv_ema_variance = None
                worker._prepare_varlen_optimizer_window = lambda version: self.fixture.packs(mode, bad=False)
                original = monitoring.RawTokenKLState.observe
                states = []

                def observe(state, delta):
                    self.assertIs(worker._ppo_raw_kl_state, state)
                    states.append(state)
                    return original(state, delta)

                with mock.patch.object(monitoring.RawTokenKLState, "observe", new=observe):
                    result = self.fixture.run_window(worker)
                self.assertEqual(len(states), 3)
                self.assertEqual(len({id(state) for state in states}), 1)
                self.assertEqual(result["raw_kl_token_count"], 9)
                self.assertEqual(result["raw_kl_nonfinite_tokens"], 0)
                self.assertEqual(result["k2_kl"], result["raw_k2_kl"])
                self.assertEqual(result["k3_kl"], result["raw_k3_kl"])
                self.assertIsNone(worker._ppo_raw_kl_state)
                expected_forwards = 3 if mode == "rollout" or (normalization == "ema_zscore" and not first_ema) else 6
                self.assertEqual(worker._forward_ppo_token_view.call_count, expected_forwards)

    def test_guard_records_trigger_and_remaining_packs_and_resets_next_window(self):
        worker = self.fixture.worker()
        worker._prepare_varlen_optimizer_window = lambda version: self.fixture.packs()
        result = self.fixture.run_window(worker)
        self.assertEqual(result["optimizer_step_skipped"], 1)
        self.assertEqual(result["early_stop_microbatch"], 2)
        self.assertEqual(result["raw_kl_token_count"], 9)
        self.assertGreater(result["raw_k2_kl"], 100000)
        self.assertTrue(math.isinf(result["raw_k3_kl"]))
        self.assertIsNone(worker._ppo_raw_kl_state)
        worker._prepare_varlen_optimizer_window = lambda version: self.fixture.packs(bad=False)
        fresh = self.fixture.run_window(worker)
        self.assertEqual(fresh["optimizer_step_skipped"], 0)
        self.assertEqual(fresh["raw_kl_token_count"], 9)
        self.assertLess(fresh["raw_k2_kl"], .01)
        self.assertTrue(math.isfinite(fresh["raw_k3_kl"]))

    def test_failed_training_pack_cleans_monitor_state(self):
        worker = self.fixture.worker()
        worker._prepare_varlen_optimizer_window = lambda version: self.fixture.packs(bad=False)
        worker._forward_ppo_token_view.side_effect = RuntimeError("training forward failed")
        with self.assertRaisesRegex(RuntimeError, "training forward failed"):
            self.fixture.run_window(worker)
        self.assertIsNone(worker._ppo_raw_kl_state)
        self.assertIsNone(worker._ppo_early_stop_state)
        worker._finalize_optimizer_step.assert_not_called()

    def test_segment_weights_both_raw_estimators_by_all_attempted_tokens(self):
        worker = self.fixture.worker()
        worker.args.max_steps = 10
        worker.args.sync_every_optimizer_steps = 3
        counts, k2s, k3s = (3, 9, 100), (.1, .4, 2.), (.2, .6, 3.)
        attempts = []

        def run(version):
            index = len(attempts)
            attempts.append(version)
            skipped = index == 2
            if not skipped:
                worker.optimizer_step += 1
            return dict(
                global_ppo_stats={name: 0. for name in agent.PPOReductionStats.names()},
                optimizer_step_skipped=float(skipped),
                global_valid_token_count=counts[index], global_valid_trajectory_count=1,
                global_version_lag_sum=0, global_sample_count=1,
                global_pack_count=1, global_pack_token_count=2 * counts[index],
                loss_mean=0, value_loss_mean=0, kl_trajectory_mean=0,
                kl_token_mean=0, clip_fraction=0, current_lr=.01,
                raw_k2_kl=k2s[index], raw_k3_kl=k3s[index],
                raw_kl_token_count=counts[index], raw_kl_nonfinite_tokens=0,
                k2_kl=k2s[index], k3_kl=k3s[index],
            )

        worker._run_ppo_optimizer_step = run
        with mock.patch.object(agent.dist, "barrier"), mock.patch.dict(os.environ, {}, clear=True), \
                contextlib.redirect_stdout(io.StringIO()):
            result = worker.train_until_next_sync(3)
        self.assertEqual(len(attempts), 3)
        self.assertEqual(result["optimizer_steps_run"], 2)
        self.assertEqual(result["segment_raw_kl_token_count"], 112)
        self.assertEqual(result["segment_raw_kl_nonfinite_tokens"], 0)
        self.assertAlmostEqual(result["segment_k2_kl"], sum(n * k for n, k in zip(counts, k2s)) / 112)
        self.assertAlmostEqual(result["segment_k3_kl"], sum(n * k for n, k in zip(counts, k3s)) / 112)


if __name__ == "__main__":
    unittest.main()
