"""CPU integration coverage of token filtering in the production PPO trainer."""

import copy
import contextlib
from dataclasses import replace
import io
import math
import os
import unittest
from unittest import mock

import torch

from accerl_agent import agent_textworld as agent
from accerl_agent import test_rollout_gae as fixtures
from accerl_agent import test_accerl_early_stop as early_stop_fixtures


class AcceRLTokenFilterTests(unittest.TestCase):
    def worker(self, mode="jit", normalization="ema_zscore", clip_mode="ppo", threshold=0.05,
               token_threshold=None):
        worker = early_stop_fixtures.AcceRLEarlyStopTests().worker(mode, normalization, clip_mode, threshold)
        worker.args.token_level_filter = True
        if token_threshold is not None:
            worker.args.token_filter_kl_threshold = token_threshold
        worker.args.sapo_tau_pos = 1.0
        worker.args.sapo_tau_neg = 1.05
        return worker

    @staticmethod
    def packs(mode="jit", bad=True):
        # A finite policy outlier must still contribute its original K3 loss.
        # The early-stop fixture deliberately uses an overflowing ratio instead.
        make_sample = fixtures.frozen if mode == "rollout" else fixtures.sample
        source = make_sample()
        middle = replace(source, response_logprobs=(-1.2,) * 3) if bad else source
        return [fixtures.pack([source]), fixtures.pack([middle]), fixtures.pack([source])]

    @staticmethod
    def run_window(worker):
        return early_stop_fixtures.AcceRLEarlyStopTests().run_window(worker)

    def token_view(self, worker, *, old=(-0.25, -1.2, -0.25)):
        template = worker._forward_ppo_token_view(fixtures.pack([fixtures.sample()]).batch)
        return replace(
            template,
            current_logprobs=torch.full((3,), -0.2, requires_grad=True),
            old_logprobs=torch.tensor(old),
            current_values=torch.full((3,), 0.3, requires_grad=True),
        )

    def test_mixed_token_loss_preserves_denominator_and_critic_gradients(self):
        worker = self.worker()
        worker.args.old_new_kl_coef = 0.7
        worker._ppo_token_filter_state = agent.K2TokenFilterState()
        view = self.token_view(worker)
        advantages = torch.tensor([1.0, 100.0, 3.0])
        returns = torch.tensor([1.0, 2.0, 3.0])
        loss, packed_stats = worker._compute_ppo_loss_from_targets_unchecked(
            view, raw_advantages=advantages, actor_advantages=advantages, returns=returns,
        )
        stats = agent.PPOReductionStats.unpack(packed_stats).to_float_dict()
        ratio = math.exp(0.05)
        policy = -ratio * 4 / 3
        kl = (2 * (ratio - 1 - 0.05) + math.expm1(1.0) - 1.0) / 3
        critic = 0.5 * (returns - 0.3).square().mean().item()
        self.assertAlmostEqual(loss.item(), policy + 0.5 * critic + 0.7 * kl, places=6)
        self.assertAlmostEqual(stats["policy_trajectory_sum"], policy, places=6)
        self.assertAlmostEqual(stats["kl_trajectory_sum"], kl, places=6)
        self.assertAlmostEqual(stats["value_loss_trajectory_sum"], critic, places=6)
        self.assertEqual(stats["valid_trajectory_count"], 1)
        self.assertEqual(stats["raw_advantage_count"], 3)
        loss.backward()
        expected_actor = torch.tensor([
            (-ratio + 0.7 * (ratio - 1)) / 3,
            0.7 * math.expm1(1.0) / 3,
            (-3 * ratio + 0.7 * (ratio - 1)) / 3,
        ])
        torch.testing.assert_close(view.current_logprobs.grad, expected_actor)
        torch.testing.assert_close(view.current_values.grad, 0.5 * (0.3 - returns) / 3)
        metrics = worker._ppo_token_filter_state.finalize()
        self.assertEqual(metrics["token_filter/action_tokens"], 3)
        self.assertEqual(metrics["token_filter/kept_tokens"], 2)
        self.assertEqual(metrics["token_filter/masked_tokens"], 1)
        self.assertAlmostEqual(metrics["token_filter/kept_k2_kl"], 0.5 * 0.05 ** 2)

    def test_raw_kl_keeps_original_unequal_episode_denominators(self):
        worker = self.worker(token_threshold=0.02)
        worker.args.old_new_kl_coef = 0.7
        worker._ppo_token_filter_state = agent.K2TokenFilterState(threshold=0.02)
        short = replace(fixtures.sample(), response_spans=((2, 3),),
                        response_logprobs=(-0.2,), response_rewards=(1.0,))
        template = worker._forward_ppo_token_view(fixtures.pack([short, fixtures.sample()]).batch)
        delta = torch.tensor([0.3, 0.05, 0.4, -0.1])
        view = replace(template,
                       current_logprobs=torch.full((4,), -0.2, requires_grad=True),
                       old_logprobs=-0.2 - delta)
        advantages = torch.zeros(4)
        loss, packed = worker._compute_ppo_loss_from_targets_unchecked(
            view, raw_advantages=advantages, actor_advantages=advantages,
            returns=view.current_values.detach(),
        )
        expected_tokens = torch.expm1(delta) - delta
        expected_episode_sum = expected_tokens[0] + expected_tokens[1:].mean()
        stats = agent.PPOReductionStats.unpack(packed).to_float_dict()
        self.assertEqual(stats["valid_trajectory_count"], 2)
        self.assertAlmostEqual(stats["kl_trajectory_sum"], expected_episode_sum.item())
        self.assertAlmostEqual(stats["kl_token_sum"], expected_tokens.sum().item())
        self.assertAlmostEqual(loss.item(), 0.7 * expected_episode_sum.item())
        # The optimizer divides this sum by the original number of episodes.
        (loss / 2).backward()
        torch.testing.assert_close(view.current_logprobs.grad,
                                   0.7 * torch.expm1(delta) / torch.tensor([2., 6., 6., 6.]))
        metrics = worker._ppo_token_filter_state.finalize()
        self.assertEqual(metrics["token_filter/masked_tokens"], 2)

    def test_finite_outliers_are_filtered_before_exp_for_each_policy_objective(self):
        for clip_mode in ("ppo", "gipo", "sapo"):
            with self.subTest(clip_mode=clip_mode):
                worker = self.worker(clip_mode=clip_mode)
                worker._prepare_varlen_optimizer_window = lambda version: self.packs()
                observed_gradients = []
                original_commit = worker._finalize_optimizer_step.side_effect

                def commit():
                    observed_gradients.append((worker.logprob.grad.clone(), worker.value.grad.clone()))
                    return original_commit()

                worker._finalize_optimizer_step.side_effect = commit
                original_exp = torch.exp

                def bounded_exp(value, *args, **kwargs):
                    self.assertTrue(torch.isfinite(value).all())
                    self.assertLess(value.max().item(), 0.15, "rejected policy log-ratio reached exponentiation")
                    return original_exp(value, *args, **kwargs)

                with mock.patch.object(torch, "exp", side_effect=bounded_exp):
                    result = self.run_window(worker)
                self.assertEqual(result["early_stop"], 0)
                self.assertEqual(result["optimizer_step_skipped"], 0)
                self.assertEqual(result["token_filter/action_tokens"], 9)
                self.assertEqual(result["token_filter/kept_tokens"], 6)
                self.assertEqual(result["token_filter/masked_tokens"], 3)
                self.assertEqual(result["token_filter/threshold"], 0.01)
                self.assertEqual(worker.train_micro_step, 3)
                self.assertEqual(worker.optimizer_step, 1)
                worker._finalize_optimizer_step.assert_called_once_with()
                worker.scheduler.step.assert_called_once_with()
                self.assertNotEqual(observed_gradients[0][0].item(), 0)
                self.assertNotEqual(observed_gradients[0][1].item(), 0)
                self.assertIsNone(worker._ppo_early_stop_state)
                self.assertIsNone(worker._ppo_token_filter_state)

    def test_token_threshold_is_independent_of_batch_guard_threshold(self):
        results = []
        parameters = []
        for threshold in (0, 1e-9, 1000000):
            worker = self.worker(threshold=threshold, token_threshold=0.02)
            worker._prepare_varlen_optimizer_window = lambda version: self.packs()
            with mock.patch.object(agent.K2EarlyStopState, "__init__", side_effect=AssertionError("batch guard enabled")):
                results.append(self.run_window(worker))
            parameters.append((worker.logprob.detach().clone(), worker.value.detach().clone()))
        for result, current in zip(results[1:], parameters[1:]):
            self.assertEqual(result["token_filter/masked_tokens"], 3)
            self.assertEqual(result["token_filter/threshold"], 0.02)
            self.assertEqual(result["loss_mean"], results[0]["loss_mean"])
            for value, expected in zip(current, parameters[0]):
                torch.testing.assert_close(value, expected, rtol=0, atol=0)

    def test_custom_token_threshold_changes_actor_mask_without_changing_critic_gradient(self):
        results, gradients = [], []
        for token_threshold in (0.01, 0.02):
            worker = self.worker(clip_mode="gipo", token_threshold=token_threshold)
            worker.args.old_new_kl_coef = 0.7
            # K2=.5*.19^2=.01805 is safely between the two thresholds.
            old_logprob = worker.logprob.detach().item() - 0.19
            source = replace(fixtures.sample(), response_logprobs=(old_logprob,) * 3)
            worker._prepare_varlen_optimizer_window = lambda version: [fixtures.pack([source])]
            original_commit = worker._finalize_optimizer_step.side_effect

            def commit():
                gradients.append((worker.logprob.grad.clone(), worker.value.grad.clone()))
                return original_commit()

            worker._finalize_optimizer_step.side_effect = commit
            results.append(self.run_window(worker))
        self.assertEqual(results[0]["token_filter/threshold"], 0.01)
        self.assertEqual(results[1]["token_filter/threshold"], 0.02)
        self.assertEqual(results[0]["token_filter/kept_tokens"], 0)
        self.assertEqual(results[1]["token_filter/kept_tokens"], 3)
        self.assertEqual(results[0]["optimizer_step_skipped"], 0)
        self.assertEqual(results[1]["optimizer_step_skipped"], 0)
        self.assertAlmostEqual(results[0]["kl_trajectory_mean"], math.expm1(.19) - .19)
        self.assertEqual(results[0]["kl_trajectory_mean"], results[1]["kl_trajectory_mean"])
        self.assertAlmostEqual(gradients[0][0].item(), 0.7 * math.expm1(.19), places=6)
        self.assertNotEqual(gradients[1][0].item(), gradients[0][0].item())
        torch.testing.assert_close(gradients[0][1], gradients[1][1], rtol=0, atol=0)
        self.assertEqual(results[0]["value_loss_mean"], results[1]["value_loss_mean"])

    def test_legacy_namespace_falls_back_to_default_token_threshold(self):
        worker = self.worker()
        self.assertFalse(hasattr(worker.args, "token_filter_kl_threshold"))
        worker._prepare_varlen_optimizer_window = lambda version: self.packs()
        result = self.run_window(worker)
        self.assertEqual(result["token_filter/threshold"], 0.01)
        self.assertEqual(result["token_filter/masked_tokens"], 3)

    def test_zero_token_threshold_keeps_exact_ratio_one_without_disabling_filter(self):
        worker = self.worker(token_threshold=0)
        current = worker.logprob.detach().item()
        source = replace(fixtures.sample(), response_logprobs=(current, current - 0.05, current - 0.19))
        worker._prepare_varlen_optimizer_window = lambda version: [fixtures.pack([source])]
        result = self.run_window(worker)
        self.assertEqual(result["token_filter/threshold"], 0)
        self.assertEqual(result["token_filter/kept_tokens"], 1)
        self.assertEqual(result["token_filter/masked_tokens"], 2)
        self.assertEqual(result["optimizer_step_skipped"], 0)

    def test_observes_training_packs_once_and_skips_target_prepass(self):
        cases = (("jit", "ema_zscore", False), ("jit", "optimizer_window", False),
                 ("jit", "ema_zscore", True), ("rollout", "optimizer_window", False))
        for mode, normalization, initialize_ema in cases:
            with self.subTest(mode=mode, normalization=normalization, initialize_ema=initialize_ema):
                worker = self.worker(mode, normalization)
                if initialize_ema:
                    worker.ppo_adv_ema_mean = worker.ppo_adv_ema_variance = None
                worker._prepare_varlen_optimizer_window = lambda version: self.packs(mode)
                original_observe = agent.K2TokenFilterState.observe
                observed = []

                def observe(state, *args, **kwargs):
                    self.assertIs(worker._ppo_token_filter_state, state)
                    observed.append(state)
                    return original_observe(state, *args, **kwargs)

                with mock.patch.object(agent.K2TokenFilterState, "observe", new=observe):
                    result = self.run_window(worker)
                self.assertEqual(len(observed), 3)
                self.assertEqual(len({id(state) for state in observed}), 1)
                self.assertEqual(result["token_filter/action_tokens"], 9)
                self.assertEqual(result["token_filter/masked_tokens"], 3)
                expected_forwards = 3 if mode == "rollout" or (normalization == "ema_zscore" and not initialize_ema) else 6
                self.assertEqual(worker._forward_ppo_token_view.call_count, expected_forwards)
                self.assertEqual(worker.optimizer_step, 1)

    def test_all_masked_policy_tokens_keep_raw_kl_and_critic_training(self):
        worker = self.worker()
        worker.args.old_new_kl_coef = 0.7
        worker._ppo_token_filter_state = agent.K2TokenFilterState()
        view = self.token_view(worker, old=(-1.2,) * 3)
        advantages = torch.tensor([1.0, 2.0, 3.0])
        returns = torch.tensor([1.0, 2.0, 3.0])
        loss, stats = worker._compute_ppo_loss_from_targets_unchecked(
            view, raw_advantages=advantages, actor_advantages=advantages, returns=returns,
        )
        loss.backward()
        torch.testing.assert_close(view.current_logprobs.grad, torch.full((3,), 0.7 * math.expm1(1.0) / 3))
        torch.testing.assert_close(view.current_values.grad, 0.5 * (0.3 - returns) / 3)
        unpacked = agent.PPOReductionStats.unpack(stats).to_float_dict()
        self.assertEqual(unpacked["policy_trajectory_sum"], 0)
        self.assertAlmostEqual(unpacked["kl_trajectory_sum"], math.expm1(1.0) - 1.0, places=6)
        worker._ppo_token_filter_state = None
        source = replace(fixtures.sample(), response_logprobs=(-1.2,) * 3)
        worker._prepare_varlen_optimizer_window = lambda version: [fixtures.pack([source])]
        result = self.run_window(worker)
        self.assertEqual(result["token_filter/kept_tokens"], 0)
        self.assertEqual(result["optimizer_step_skipped"], 0)
        self.assertEqual(worker.optimizer_step, 1)

    def test_nonfinite_action_logprob_discards_joint_window_without_changing_adam(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                worker = self.worker()
                packs = self.packs(bad=False)
                packs[1].batch["response_logprobs"][1] = bad
                worker._prepare_varlen_optimizer_window = lambda version: packs
                parameters = [worker.logprob.detach().clone(), worker.value.detach().clone()]
                adam = copy.deepcopy(worker.optimizer.state_dict())
                ema = worker.ppo_adv_ema_mean, worker.ppo_adv_ema_variance
                result = self.run_window(worker)
                self.assertEqual(result["early_stop"], 0)
                self.assertEqual(result["optimizer_step_skipped"], 1)
                self.assertEqual(result["token_filter/nonfinite_tokens"], 1)
                self.assertEqual(worker.train_micro_step, 3)
                worker._finalize_optimizer_step.assert_not_called()
                worker.scheduler.step.assert_not_called()
                for current, expected in zip((worker.logprob, worker.value), parameters):
                    torch.testing.assert_close(current, expected, rtol=0, atol=0)
                    self.assertIsNone(current.grad)
                early_stop_fixtures._assert_same_state(self, worker.optimizer.state_dict(), adam)
                self.assertEqual((worker.ppo_adv_ema_mean, worker.ppo_adv_ema_variance), ema)
                self.assertIsNone(worker._ppo_early_stop_state)
                self.assertIsNone(worker._ppo_token_filter_state)
                worker._prepare_varlen_optimizer_window = lambda version: self.packs(bad=False)
                clean = self.run_window(worker)
                self.assertEqual(clean["optimizer_step_skipped"], 0)
                self.assertEqual(clean["token_filter/nonfinite_tokens"], 0)
                self.assertEqual(clean["token_filter/masked_tokens"], 0)

    def test_raw_k3_overflow_discards_window_without_changing_adam_ema_or_lr(self):
        worker = self.worker()
        worker.args.old_new_kl_coef = 0.7
        # Every action logprob and K2 is finite, but expm1(raw_log_ratio)
        # overflows. Policy masking must not silently remove that regularizer.
        worker._prepare_varlen_optimizer_window = lambda version: early_stop_fixtures.AcceRLEarlyStopTests().packs()
        parameters = [worker.logprob.detach().clone(), worker.value.detach().clone()]
        adam = copy.deepcopy(worker.optimizer.state_dict())
        ema = worker.ppo_adv_ema_mean, worker.ppo_adv_ema_variance
        lr = worker.optimizer.param_groups[0]["lr"]
        result = self.run_window(worker)
        self.assertEqual(result["early_stop"], 0)
        self.assertEqual(result["optimizer_step_skipped"], 1)
        self.assertEqual(result["token_filter/nonfinite_tokens"], 0)
        self.assertEqual(result["token_filter/invalid_microbatches"], 1)
        self.assertEqual(result["token_filter/masked_tokens"], 3)
        self.assertTrue(math.isinf(result["raw_k3_kl"]))
        self.assertEqual(worker.train_micro_step, 3)
        worker._finalize_optimizer_step.assert_not_called()
        worker.scheduler.step.assert_not_called()
        for current, expected in zip((worker.logprob, worker.value), parameters):
            torch.testing.assert_close(current, expected, rtol=0, atol=0)
            self.assertIsNone(current.grad)
        early_stop_fixtures._assert_same_state(self, worker.optimizer.state_dict(), adam)
        self.assertEqual((worker.ppo_adv_ema_mean, worker.ppo_adv_ema_variance), ema)
        self.assertEqual(worker.optimizer.param_groups[0]["lr"], lr)
        self.assertIsNone(worker._ppo_token_filter_state)
        worker._prepare_varlen_optimizer_window = lambda version: self.packs(bad=False)
        clean = self.run_window(worker)
        self.assertEqual(clean["optimizer_step_skipped"], 0)
        self.assertEqual(clean["token_filter/invalid_microbatches"], 0)
        worker._finalize_optimizer_step.assert_called_once_with()
        worker.scheduler.step.assert_called_once_with()

    def test_failed_window_clears_filter_and_batch_guard(self):
        worker = self.worker()
        worker._prepare_varlen_optimizer_window = mock.Mock(side_effect=RuntimeError("sample failure"))
        with self.assertRaisesRegex(RuntimeError, "sample failure"):
            self.run_window(worker)
        self.assertIsNone(worker._ppo_early_stop_state)
        self.assertIsNone(worker._ppo_token_filter_state)
        worker._finalize_optimizer_step.assert_not_called()

    def test_all_masked_without_critic_or_kl_loss_skips_momentum_only_update(self):
        worker = self.worker()
        worker.args.value_loss_coef = 0
        worker.args.old_new_kl_coef = 0
        source = replace(fixtures.sample(), response_logprobs=(-1.2,) * 3)
        worker._prepare_varlen_optimizer_window = lambda version: [fixtures.pack([source])]
        parameters = [worker.logprob.detach().clone(), worker.value.detach().clone()]
        adam = copy.deepcopy(worker.optimizer.state_dict())
        result = self.run_window(worker)
        self.assertEqual(result["token_filter/kept_tokens"], 0)
        self.assertEqual(result["optimizer_step_skipped"], 1)
        self.assertEqual(result["early_stop"], 0)
        worker._finalize_optimizer_step.assert_not_called()
        worker.scheduler.step.assert_not_called()
        for current, expected in zip((worker.logprob, worker.value), parameters):
            torch.testing.assert_close(current, expected, rtol=0, atol=0)
        early_stop_fixtures._assert_same_state(self, worker.optimizer.state_dict(), adam)

    def test_all_policy_tokens_masked_with_only_raw_kl_still_commits_update(self):
        worker = self.worker()
        worker.args.value_loss_coef = 0
        worker.args.old_new_kl_coef = 0.7
        old_logprob = worker.logprob.detach().item() - 1.0
        source = replace(fixtures.sample(), response_logprobs=(old_logprob,) * 3)
        worker._prepare_varlen_optimizer_window = lambda version: [fixtures.pack([source])]
        gradients = []
        original_commit = worker._finalize_optimizer_step.side_effect

        def commit():
            gradients.append((worker.logprob.grad.clone(), worker.value.grad.clone()))
            return original_commit()

        worker._finalize_optimizer_step.side_effect = commit
        result = self.run_window(worker)
        self.assertEqual(result["token_filter/kept_tokens"], 0)
        self.assertEqual(result["optimizer_step_skipped"], 0)
        self.assertEqual(result["early_stop"], 0)
        self.assertEqual(result["global_ppo_stats"]["policy_trajectory_sum"], 0)
        self.assertAlmostEqual(result["kl_trajectory_mean"], math.expm1(1.0) - 1.0, places=6)
        self.assertAlmostEqual(gradients[0][0].item(), 0.7 * math.expm1(1.0), places=6)
        self.assertEqual(gradients[0][1].item(), 0)
        self.assertEqual(worker.optimizer_step, 1)
        worker._finalize_optimizer_step.assert_called_once_with()
        worker.scheduler.step.assert_called_once_with()

    def test_unsafe_model_output_discards_window_even_with_finite_action_logprobs(self):
        worker = self.worker()
        worker._prepare_varlen_optimizer_window = lambda version: self.packs(bad=False)
        original_forward = worker._forward_ppo_token_view.side_effect
        calls = []

        def forward(*args, **kwargs):
            view = original_forward(*args, **kwargs)
            calls.append(view)
            return replace(view, model_outputs_finite=torch.tensor(len(calls) != 2))

        worker._forward_ppo_token_view.side_effect = forward
        result = self.run_window(worker)
        self.assertEqual(result["token_filter/nonfinite_tokens"], 0)
        self.assertEqual(result["token_filter/invalid_microbatches"], 1)
        self.assertEqual(result["optimizer_step_skipped"], 1)
        self.assertEqual(worker.train_micro_step, 3)
        worker._finalize_optimizer_step.assert_not_called()
        worker.scheduler.step.assert_not_called()

    def test_nonfinite_current_values_discard_window_and_keep_backward_schedule(self):
        worker = self.worker()
        worker._prepare_varlen_optimizer_window = lambda version: self.packs(bad=False)
        original_forward = worker._forward_ppo_token_view.side_effect
        calls = []

        def forward(*args, **kwargs):
            view = original_forward(*args, **kwargs)
            calls.append(view)
            if len(calls) == 2:
                values = view.current_values + torch.tensor([0.0, float("nan"), 0.0])
                view = replace(view, current_values=values)
            return view

        worker._forward_ppo_token_view.side_effect = forward
        result = self.run_window(worker)
        self.assertEqual(result["token_filter/nonfinite_tokens"], 0)
        self.assertEqual(result["token_filter/invalid_microbatches"], 1)
        self.assertEqual(result["optimizer_step_skipped"], 1)
        self.assertEqual(worker.train_micro_step, 3)
        self.assertIsNone(worker.logprob.grad)
        self.assertIsNone(worker.value.grad)
        worker._finalize_optimizer_step.assert_not_called()

    def test_segment_metrics_sum_counts_and_weight_retained_kl_by_tokens(self):
        worker = self.worker()
        worker.args.max_steps = 3
        worker.args.sync_every_optimizer_steps = 2
        windows = iter((self.packs(), self.packs(bad=False)))
        worker._prepare_varlen_optimizer_window = lambda version: next(windows)
        original_run = worker._run_ppo_optimizer_step
        steps = []

        def run(version):
            result = original_run(version)
            steps.append(result)
            return result

        worker._run_ppo_optimizer_step = run
        with mock.patch.object(agent.dist, "all_reduce"), mock.patch.object(agent.dist, "barrier"), \
                mock.patch.object(agent.dist, "is_initialized", return_value=False), \
                mock.patch.dict(os.environ, {}, clear=True), contextlib.redirect_stdout(io.StringIO()):
            result = worker.train_until_next_sync(2)
        self.assertEqual(result["optimizer_steps_run"], 2)
        self.assertEqual(result["token_filter/action_tokens"], 18)
        self.assertEqual(result["token_filter/kept_tokens"], 15)
        self.assertEqual(result["token_filter/masked_tokens"], 3)
        self.assertAlmostEqual(result["token_filter/masked_fraction"], 1 / 6)
        expected = sum(step["token_filter/kept_k2_kl"] * step["token_filter/kept_tokens"] for step in steps) / 15
        self.assertAlmostEqual(result["token_filter/kept_k2_kl"], expected)
        self.assertAlmostEqual(result["token_filter/k2_kl"], sum(step["k2_kl"] for step in steps) / 2)
        self.assertEqual(result["segment_early_stop_fraction"], 0)


class AcceRLTokenFilterCLITests(unittest.TestCase):
    def setUp(self):
        self.fixture = early_stop_fixtures.AcceRLEarlyStopCLITests()
        self.fixture.setUp()

    def test_default_disabled_and_ppo_flag_accepted(self):
        args = self.fixture.parse([])
        self.assertFalse(args.token_level_filter)
        self.assertEqual(args.token_filter_kl_threshold, 0.01)
        for threshold in ("0", "0.01"):
            args = self.fixture.parse(["--rl-algorithm", "ppo", "--token-level-filter", "--early-stop-kl", threshold])
            self.assertTrue(args.token_level_filter)
            self.fixture.production["validate_args"](args)

    def test_custom_token_threshold_does_not_enable_filter_by_itself(self):
        args = self.fixture.parse(["--token-filter-kl-threshold", "0.02"])
        self.assertFalse(args.token_level_filter)
        self.assertEqual(args.token_filter_kl_threshold, 0.02)
        self.fixture.production["validate_args"](args)

    def test_custom_token_threshold_is_independent_of_window_guard(self):
        args = self.fixture.parse([
            "--rl-algorithm", "ppo", "--token-level-filter",
            "--token-filter-kl-threshold", "0.02", "--early-stop-kl", "0.123",
        ])
        self.assertTrue(args.token_level_filter)
        self.assertEqual(args.token_filter_kl_threshold, 0.02)
        self.assertEqual(args.early_stop_kl, 0.123)
        self.fixture.production["validate_args"](args)

    def test_zero_token_threshold_is_valid_and_filter_stays_enabled(self):
        args = self.fixture.parse([
            "--rl-algorithm", "ppo", "--token-level-filter", "--token-filter-kl-threshold", "0",
        ])
        self.assertTrue(args.token_level_filter)
        self.assertEqual(args.token_filter_kl_threshold, 0)
        self.fixture.production["validate_args"](args)

    def test_negative_and_nonfinite_token_thresholds_are_rejected(self):
        for enabled in (False, True):
            for threshold in ("-1", "nan", "inf", "-inf"):
                with self.subTest(filter_enabled=enabled, threshold=threshold):
                    extra = ["--rl-algorithm", "ppo", f"--token-filter-kl-threshold={threshold}"]
                    if enabled:
                        extra.append("--token-level-filter")
                    args = self.fixture.parse(extra)
                    with self.assertRaisesRegex(ValueError, "token-filter-kl-threshold.*finite.*nonnegative"):
                        self.fixture.production["validate_args"](args)

    def test_grpo_rejects_filter_even_when_batch_guard_disabled(self):
        args = self.fixture.parse(["--rl-algorithm", "grpo", "--token-level-filter"])
        with self.assertRaisesRegex(ValueError, "token-level-filter.*ppo"):
            self.fixture.production["validate_args"](args)


if __name__ == "__main__":
    unittest.main()
