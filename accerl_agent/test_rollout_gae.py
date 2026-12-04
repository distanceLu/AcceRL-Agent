from __future__ import annotations

import asyncio
from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

from accerl_agent import agent_textworld as agent
from accerl_agent.rl_data import (
    RawPPOSample, compute_batched_token_gae, freeze_rollout_ppo_targets,
    textworld_ppo_boundary_is_terminal,
)
from accerl_agent.rollout_critic import (
    RolloutCriticClient, RolloutCriticWorker, all_worker_rpc,
)


def sample(boundary="terminated"):
    return RawPPOSample(
        input_ids=tuple(range(7)), response_spans=((2, 4), (5, 6)),
        response_logprobs=(-0.2, -0.2, -0.2), response_rewards=(0.0, 1.0, 2.0),
        boundary_kind=boundary, behavior_version=2,
    )


def frozen(boundary="terminated", *, action_discount=False):
    return freeze_rollout_ppo_targets(
        sample(boundary), [10, 0.5, 0.8, 20, 1.2, 30, 2],
        value_version=7, gamma=0.9, gae_lambda=0.8,
        action_discount=action_discount,
    )


def pack(samples, *, action_discount=False):
    batch = agent._make_ppo_varlen_batch_unchecked(samples, action_discount=action_discount)
    return agent.PreparedVarlenPack(
        batch=batch, total_token_count=sum(len(s.input_ids) for s in samples),
        valid_token_count=len(batch["target_indices"]),
        max_seqlen=max(len(s.input_ids) for s in samples),
        version_lag_sum=0, sample_count=len(samples), valid_trajectory_count=len(samples),
    )


class TargetTests(unittest.TestCase):
    def test_terminal_and_truncated_targets_match_scalar_reference(self):
        rewards = sample().response_rewards
        values = [0.5, 0.8, 1.2]
        for action_discount, discounts in ((False, [0.9] * 3), (True, [1.0, 0.9, 0.9])):
            for boundary, bootstrap in (("terminated", 0), ("truncated", 2)):
                with self.subTest(boundary=boundary, action_discount=action_discount):
                    result = frozen(boundary, action_discount=action_discount)
                    next_values = [*values[1:], bootstrap]
                    expected = [0.0] * 3
                    running = 0
                    for index in reversed(range(3)):
                        discount = discounts[index]
                        delta = rewards[index] + discount * next_values[index] - values[index]
                        running = delta + discount * 0.8 * running
                        expected[index] = running
                    torch.testing.assert_close(torch.tensor(result.raw_advantages), torch.tensor(expected))
                    torch.testing.assert_close(torch.tensor(result.returns), torch.tensor(expected) + torch.tensor(values))
                    self.assertEqual(result.value_version, 7)
                    self.assertEqual(result.response_logprobs, sample().response_logprobs)

    def test_action_mask_must_align_with_valid_timeline(self):
        rewards = torch.tensor([[0.0, 1.0, 9.0]])
        base_args = {
            "rewards": rewards, "baseline_values": torch.zeros_like(rewards),
            "valid_mask": torch.tensor([[True, True, False]]),
            "terminated": torch.tensor([[False, False, False]]),
            "truncated": torch.tensor([[False, True, False]]),
            "bootstrap_values": torch.tensor([2.0]), "gamma": 0.9, "gae_lambda": 0.8,
        }
        advantages, returns, deltas = compute_batched_token_gae(
            **base_args, action_end_mask=torch.tensor([[False, True, False]]),
        )
        torch.testing.assert_close(deltas, torch.tensor([[0.0, 2.8, 0.0]]))
        torch.testing.assert_close(advantages, torch.tensor([[2.24, 2.8, 0.0]]))
        torch.testing.assert_close(returns, advantages)
        for invalid_mask in ([[True, True]], [[False, True, True]], [[True, False, False]]):
            with self.subTest(action_end_mask=invalid_mask), self.assertRaises(ValueError):
                compute_batched_token_gae(**base_args, action_end_mask=torch.tensor(invalid_mask))

    def test_boundary_semantics_unchanged(self):
        for reason in ("won", "lost", "step_limit", "history_limit"):
            self.assertTrue(textworld_ppo_boundary_is_terminal(reason))
        self.assertFalse(textworld_ppo_boundary_is_terminal("environment_done_without_terminal_signal"))

    def test_targets_are_immutable_and_cannot_be_recomputed(self):
        result = frozen()
        with self.assertRaises(FrozenInstanceError):
            result.value_version = 8
        with self.assertRaisesRegex(ValueError, "already frozen"):
            freeze_rollout_ppo_targets(result, [0] * 7, value_version=8, gamma=1, gae_lambda=1)
        buffer = agent.ReplayBufferActor.__ray_metadata__.modified_class(8, 0)
        buffer.add_samples([result])
        self.assertEqual(buffer.sample(1)[0], buffer.sample(1)[0])
        self.assertEqual(buffer.get_stats()["size"], 1)

    def test_invalid_frozen_fields_rejected(self):
        for fields in (
            {"raw_advantages": (1, 2, 3)},
            {"raw_advantages": (1,), "returns": (2,), "value_version": 0},
            {"raw_advantages": (1, 2, float("nan")), "returns": (1, 2, 3), "value_version": 0},
            {"raw_advantages": (1, 2, 3), "returns": (1, 2, 3), "value_version": -1},
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                replace(sample(), **fields)

    def test_packing_preserves_targets_and_rejects_mixed_modes(self):
        examples = [frozen(), frozen("truncated")]
        batch = pack(examples).batch
        self.assertEqual(batch["raw_advantages"].tolist(), list(examples[0].raw_advantages + examples[1].raw_advantages))
        self.assertEqual(batch["returns"].tolist(), list(examples[0].returns + examples[1].returns))
        self.assertNotIn("raw_advantages", pack([sample()]).batch)
        with self.assertRaisesRegex(ValueError, "mix"):
            pack([sample(), frozen()])

    def test_packed_action_ends_align_with_generated_tokens(self):
        examples = [sample(), sample("truncated")]
        batch = pack(examples, action_discount=True).batch
        self.assertEqual(batch["response_action_ends"].dtype, torch.bool)
        self.assertEqual(batch["response_action_ends"].tolist(), [False, True, True] * 2)
        self.assertNotIn("response_action_ends", pack(examples).batch)

    def test_cli_switch_selects_joint_ablation_and_keeps_default(self):
        base = ["test", "--model-path", "/tmp/model", "--tw-game-dir", "/tmp/games", "--train-token-budget", "8192", "--ppo-advantage-normalization", "ema_zscore"]
        with mock.patch("sys.argv", base):
            args = agent.parse_args()
        self.assertEqual((args.ppo_gae_mode, args.ppo_advantage_normalization), ("jit", "ema_zscore"))
        with mock.patch("sys.argv", base + ["--ppo-gae-mode", "rollout"]):
            args = agent.parse_args()
        self.assertEqual(args.ppo_advantage_normalization, "optimizer_window")
        self.assertEqual(args.vllm_max_model_len, args.tw_history_token_window)

    def test_cli_window_advantage_selects_trainer_side_exact_normalization(self):
        argv = [
            "test", "--model-path", "/tmp/model", "--tw-game-dir", "/tmp/games",
            "--train-token-budget", "8192", "--rl-algorithm", "ppo",
            "--ppo-advantage-normalization", "ema_zscore", "--window-advantage",
        ]
        with mock.patch("sys.argv", argv):
            args = agent.parse_args()
        self.assertEqual(args.ppo_gae_mode, "jit")
        self.assertEqual(args.ppo_advantage_normalization, "optimizer_window")

    def test_episode_freezes_sampled_values_and_excludes_aborted_actions(self):
        worker = agent.TextWorldRolloutWorkerActor.__new__(agent.TextWorldRolloutWorkerActor)
        worker.worker_id = 0
        worker.args = SimpleNamespace(
            rl_algorithm="ppo", ppo_gae_mode="rollout", tw_history_token_window=64,
            gae_gamma=0.9, gae_lambda=0.8,
        )
        episode = agent.TextWorldTrajectoryState(
            env=None, obs="", infos={}, latest_score=3.0, termination_reason="won",
            transcript_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        )
        for prompt, tokens, values, versions, stop, reward in (
            ([0, 1], [2, 3], [0.5, 0.8], [4, 5], "stop", 1.0),
            ([0, 1, 2, 3, 4], [5], None, None, "abort", 0.0),
            ([0, 1, 2, 3, 4, 5, 6], [7], [1.2], [6], "stop", 2.0),
        ):
            episode.step_records.append(agent.TextWorldStepRecord(
                training_result=agent.InferenceResult(
                    tokens, [-0.2] * len(tokens), [2] * len(tokens), stop, values, versions,
                ),
                prompt_ids=prompt,
                reward=reward,
            ))
        result = worker._build_textworld_episode_rl_sample(episode)
        self.assertEqual(result.response_spans, ((2, 4), (7, 8)))
        self.assertEqual(result.response_rewards, (0.0, 1.0, 2.0))
        self.assertEqual(result.value_version, 6)
        torch.testing.assert_close(torch.tensor(result.raw_advantages), torch.tensor(frozen().raw_advantages))
        torch.testing.assert_close(torch.tensor(result.returns), torch.tensor(frozen().returns))

        episode.termination_reason = "environment_done_without_terminal_signal"
        with mock.patch("builtins.print") as log:
            self.assertIsNone(worker._build_textworld_episode_rl_sample(episode))
        self.assertIn("requires a bootstrap value", log.call_args.args[0])


class TrainerTests(unittest.TestCase):
    def worker(self, mode="rollout", normalization="optimizer_window"):
        worker = agent.FSDPTrainWorker.__new__(agent.FSDPTrainWorker)
        worker.device = torch.device("cpu")
        worker.rank = 0
        worker.fsdp_world_size = 1
        worker.loss_pg = None
        worker.research = None
        worker.optimizer_step = 0
        worker.published_optimizer_steps = {}
        worker.train_micro_step = 0
        worker._ppo_forward_buffers_validated = True
        worker.ppo_adv_ema_mean = 0.25
        worker.ppo_adv_ema_variance = 2.0
        worker.args = SimpleNamespace(
            ppo_gae_mode=mode, ppo_advantage_normalization=normalization,
            train_token_budget=32, ppo_adv_norm_eps=1e-8, ppo_advantage_min_scale=1e-3,
            ppo_advantage_ema_beta=0.9, gae_gamma=0.9, gae_lambda=0.8,
            clip_mode="ppo", clip_eps=0.2, value_loss_coef=0.5, old_new_kl_coef=0,
            rl_algorithm="ppo", max_length=32,
        )
        worker.logprob = torch.nn.Parameter(torch.tensor(-0.2))
        worker.value = torch.nn.Parameter(torch.tensor(0.3))
        optimizer = torch.optim.SGD([worker.logprob, worker.value], lr=0.01)

        def forward(batch, **kwargs):
            count = len(batch["target_indices"])
            bootstrap_mask = torch.zeros(len(batch["response_counts"]), dtype=torch.bool)
            bootstrap_mask[batch["bootstrap_sample_indices"]] = True
            return agent.PPOFlatTokenView(
                current_logprobs=worker.logprob.expand(count),
                old_logprobs=batch["response_logprobs"], current_values=worker.value.expand(count),
                rewards=batch["response_rewards"], terminated=batch["response_terminated"],
                truncated=batch["response_truncated"], response_sample_indices=batch["response_sample_indices"],
                response_ordinals=batch["response_ordinals"], response_counts=batch["response_counts"],
                bootstrap_values=worker.value.expand(len(batch["response_counts"])), bootstrap_mask=bootstrap_mask,
            )

        def step():
            optimizer.step()
            optimizer.zero_grad()
            worker.optimizer_step += 1
            return 0.01

        worker._forward_ppo_token_view = mock.Mock(side_effect=forward)
        worker._finalize_optimizer_step = step
        worker._reduce_ep_dispatch_metrics = lambda: {}
        return worker

    def test_jit_and_rollout_use_the_same_action_clock(self):
        worker = self.worker("jit")
        worker.args.pbrs_reward = True
        worker.value_head = lambda hidden: worker.value.expand(len(hidden))
        truncated = replace(
            sample("truncated"), response_spans=((1, 2), (3, 6)),
            response_logprobs=(-0.2,) * 4, response_rewards=(1.0, 0.0, 0.0, 2.0),
        )
        examples = [sample(), truncated]
        batch = worker._collate_prepared_rl_samples(examples, move_to_device=False)
        selected_hidden = torch.zeros(1, batch["selected_positions"].numel(), 1)
        view = worker._ppo_value_view(batch, selected_hidden)
        self.assertIsNotNone(view.action_end_mask)
        raw_advantages, returns = worker._compute_ppo_raw_targets_unchecked(view)
        frozen_examples = [
            freeze_rollout_ppo_targets(
                example, [worker.value.item()] * len(example.input_ids),
                value_version=7, gamma=0.9, gae_lambda=0.8, action_discount=True,
            )
            for example in examples
        ]
        torch.testing.assert_close(
            raw_advantages,
            torch.tensor([value for example in frozen_examples for value in example.raw_advantages]),
        )
        torch.testing.assert_close(
            returns,
            torch.tensor([value for example in frozen_examples for value in example.returns]),
        )

    def test_global_moments_weight_tokens_across_packs_and_ranks(self):
        worker = self.worker()
        packs = [pack([replace(frozen(), raw_advantages=(1, 2, 3))]),
                 pack([replace(frozen(), raw_advantages=(4, 5, 6)), frozen()])]
        local = torch.cat([p.batch["raw_advantages"].double() for p in packs])
        other_rank = torch.tensor([20.0, -10.0], dtype=torch.float64)
        remote = torch.tensor([other_rank.sum(), other_rank.square().sum(), 2], dtype=torch.float64)
        with mock.patch.object(agent.dist, "all_reduce", side_effect=lambda tensor, **kw: tensor.add_(remote)):
            mean, std = worker._rollout_ppo_optimizer_window_moments(packs, global_valid_token_count=len(local) + 2)
        reference = torch.cat((local, other_rank))
        torch.testing.assert_close(mean, reference.mean())
        torch.testing.assert_close(std, reference.std(unbiased=False))

    def test_rollout_step_uses_fixed_returns_one_forward_and_no_gae_or_ema(self):
        worker = self.worker()
        packs = [pack([frozen()]), pack([frozen("truncated")])]
        worker._prepare_varlen_optimizer_window = lambda version: packs
        worker._compute_ppo_raw_targets_unchecked = mock.Mock(side_effect=AssertionError("JIT called"))
        worker._precompute_ppo_optimizer_window_targets = mock.Mock(side_effect=AssertionError("prepass called"))
        original_loss = worker._compute_ppo_loss_from_targets_unchecked
        losses = []

        def loss(view, **targets):
            losses.append({name: tensor.clone() for name, tensor in targets.items()})
            return original_loss(view, **targets)

        worker._compute_ppo_loss_from_targets_unchecked = loss
        with mock.patch.object(agent.dist, "all_reduce"):
            worker._run_ppo_optimizer_step(8)
            # Replay the exact same samples after updating the current critic.
            worker._run_ppo_optimizer_step(9)
        self.assertEqual(worker._forward_ppo_token_view.call_count, 4)
        self.assertNotEqual(worker.value.item(), 0.3)
        for index, targets in enumerate(losses):
            torch.testing.assert_close(targets["returns"], packs[index % 2].batch["returns"])
        normalized = torch.cat([row["actor_advantages"] for row in losses[:2]])
        self.assertAlmostEqual(normalized.mean().item(), 0, places=6)
        self.assertAlmostEqual(normalized.std(unbiased=False).item(), 1, places=6)
        self.assertEqual((worker.ppo_adv_ema_mean, worker.ppo_adv_ema_variance), (0.25, 2.0))

    def test_existing_jit_window_and_ema_paths_still_compute_gae(self):
        for normalization, forwards in (("optimizer_window", 2), ("ema_zscore", 1)):
            with self.subTest(normalization=normalization):
                worker = self.worker("jit", normalization)
                worker._prepare_varlen_optimizer_window = lambda version: [pack([sample()])]
                with mock.patch.object(agent.dist, "all_reduce"), mock.patch.object(worker, "_compute_ppo_raw_targets_unchecked", wraps=worker._compute_ppo_raw_targets_unchecked) as gae:
                    worker._run_ppo_optimizer_step(3)
                self.assertEqual(worker._forward_ppo_token_view.call_count, forwards)
                self.assertEqual(gae.call_count, 1)

    def test_replay_mode_mismatch_fails(self):
        worker = self.worker()
        with self.assertRaisesRegex(ValueError, "ppo-gae-mode"):
            worker._prepare_rl_sample(sample())
        self.assertIs(worker._prepare_rl_sample(frozen()).__class__, RawPPOSample)


class WorkerTests(unittest.TestCase):
    def test_chunked_prefill_and_mixed_requests_use_correct_positions(self):
        runner = SimpleNamespace(
            device="cpu", model_config=SimpleNamespace(get_hidden_size=lambda: 2),
            vllm_config=SimpleNamespace(
                parallel_config=SimpleNamespace(pipeline_parallel_size=1, use_ubatching=False),
                speculative_config=None, model_config=SimpleNamespace(enforce_eager=True),
            ),
            _model_forward=lambda: None,
            input_batch=SimpleNamespace(req_ids=["normal", "accerl_value_test:-random"],
                                        num_computed_tokens_cpu=[0, 0], num_prompt_tokens=[1, 3]),
            query_start_loc=SimpleNamespace(np=[0, 1, 3]),
            discard_request_mask=SimpleNamespace(np=[False, True]),
        )
        worker = RolloutCriticWorker(runner)
        worker.load({"weight": [[1, 2]], "bias": [0.5]}, 4)
        worker.capture_v1(torch.tensor([[99., 99.], [1., 2.], [3., 4.]]))
        self.assertEqual(worker.records, {})
        runner.input_batch = SimpleNamespace(req_ids=["accerl_value_test:-random"], num_computed_tokens_cpu=[2], num_prompt_tokens=[3])
        runner.query_start_loc.np = [0, 1]
        runner.discard_request_mask.np = [False]
        worker.capture_v1(torch.tensor([[5., 6.]]))
        # A refit can occur between tokens. Recomputed positions retain the
        # value already captured when the token was originally sampled.
        worker.load({"weight": [[0, 0]], "bias": [2]}, 5)
        worker.capture_v1(torch.tensor([[9., 9.]]))
        runner.input_batch.num_computed_tokens_cpu = [3]
        worker.capture_v1(torch.tensor([[8., 8.]]))
        self.assertEqual(worker.records["accerl_value_test"], {0: (17.5, 4), 1: (2.0, 5)})

    def test_v2_reprefill_uses_original_prompt_length_for_output_offsets(self):
        batch = SimpleNamespace(
            req_ids=["accerl_value_test:-random"], query_start_loc_np=[0, 1],
            num_computed_tokens_np=[5], prefill_len_np=[6], idx_mapping_np=[0],
            logits_indices=torch.tensor([0]), seq_lens=torch.tensor([5]),
        )
        runner = SimpleNamespace(
            device="cpu", model_config=SimpleNamespace(get_hidden_size=lambda: 2),
            vllm_config=SimpleNamespace(
                parallel_config=SimpleNamespace(pipeline_parallel_size=1, use_ubatching=False),
                speculative_config=None, model_config=SimpleNamespace(enforce_eager=True),
            ),
            execute_model=lambda: None,
            prepare_inputs=lambda: None,
            execute_model_state=SimpleNamespace(input_batch=batch, hidden_states=torch.tensor([[1., 2.]])),
            req_states=SimpleNamespace(prompt_len=SimpleNamespace(np=[4])),
        )
        worker = RolloutCriticWorker(runner)
        worker.load({"weight": [[1, 2]], "bias": [0.5]}, 4)
        worker.capture_v2()
        self.assertEqual(worker.records, {})
        batch.seq_lens = torch.tensor([6])
        worker.capture_v2()
        self.assertEqual(worker.records["accerl_value_test"], {2: (5.5, 4)})


class ClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_take_batches_completed_requests_and_trims_unsent_tokens(self):
        rpc = mock.AsyncMock(return_value=[{
            "accerl_value_first": {0: (1.0, 4), 1: (2.0, 5), 2: (99.0, 5)},
            "accerl_value_second": {0: (3.0, 6)},
        }])
        client = RolloutCriticClient(SimpleNamespace(engine_core=None, collective_rpc=rpc))
        results = await asyncio.gather(
            client.take("accerl_value_first:", 2),
            client.take("accerl_value_second:", 0),
        )
        self.assertEqual(results, [([1.0, 2.0], [4, 5]), ([], [])])
        rpc.assert_awaited_once_with(
            "take_rollout_values", kwargs={"keys": ["accerl_value_first", "accerl_value_second"]},
        )

    async def test_rpc_collects_all_data_parallel_engines(self):
        async def utility(*args, engine):
            return [engine]
        engine = SimpleNamespace(engine_core=SimpleNamespace(core_engines=[0, 1], _call_utility_async=utility))
        self.assertEqual(await all_worker_rpc(engine, "method"), [0, 1])


class GenerationTests(unittest.IsolatedAsyncioTestCase):
    async def test_generation_appends_values_from_retained_tokens_across_sync(self):
        def output(tokens, logprobs, reason):
            return SimpleNamespace(
                finished=True, outputs=[SimpleNamespace(token_ids=tokens, logprobs=logprobs, finish_reason=reason)],
            )

        prefixes = []
        request_ids = []

        async def generate(prompt, sampling_params, request_id):
            prefixes.append(prompt["prompt_token_ids"])
            request_ids.append(request_id)
            if len(prefixes) == 1:
                yield output([3, 4], [-0.3, -0.4], "abort")
                runner.version += 1
            else:
                yield output([5], [-0.5], "stop")

        async def take(request_id, count):
            self.assertEqual(runner._active_attempts, 1)
            self.assertEqual(request_id, request_ids[-1])
            return ([0.3, 0.4], [10, 10]) if count == 2 else ([0.5], [11])

        runner = agent.InterruptibleGenerationRunner(
            SimpleNamespace(generate=generate), collect_logprobs=True,
            rollout_critic=SimpleNamespace(take=take),
        )
        result = await runner.generate(agent.OnlineGenerationState(0, [1, 2], 4))
        self.assertEqual(prefixes, [[1, 2], [1, 2, 3, 4]])
        self.assertTrue(all(key.startswith("accerl_value_") and key.endswith(":") for key in request_ids))
        self.assertEqual(result.output_tokens, [3, 4, 5])
        self.assertEqual(result.output_logprobs, [-0.3, -0.4, -0.5])
        self.assertEqual(result.output_versions, [0, 0, 1])
        self.assertEqual(result.output_values, [0.3, 0.4, 0.5])
        self.assertEqual(result.output_value_versions, [10, 10, 11])
        self.assertEqual(runner._active_attempts, 0)


if __name__ == "__main__":
    unittest.main()
