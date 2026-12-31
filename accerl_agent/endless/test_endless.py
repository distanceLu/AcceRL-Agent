import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from accerl_agent.endless.environment import trajectory_sample
from accerl_agent.endless.state import (
    CHECKPOINT_INTERVAL, EpisodeSequence, Progress, checkpoint_name, commit_checkpoint,
    latest_checkpoint, read_checkpoint,
)


class TranscriptTests(unittest.TestCase):
    def test_observations_are_retained_but_not_trained(self):
        payload = dict(prompt_ids=[77], response_ids=[1, 2, 3, 4, 5],
                       loss_mask=[1, 1, 0, 1, 1],
                       rollout_logprobs=[-.2, -.3, 0, -.5, -.8],
                       reward=[0, 0, 0, 0, 1], versions=[1, 1, 3, 3])
        sample = trajectory_sample(19, payload, 6)
        self.assertEqual(sample.input_ids, (77, 1, 2, 3, 4, 5))
        self.assertEqual(sample.response_spans, ((1, 3), (4, 6)))
        self.assertEqual(sample.response_rewards, (0, 0, 0, 1))
        self.assertEqual(sample.response_logprobs, (-.2, -.3, -.5, -.8))
        self.assertEqual((sample.telemetry_oldest_version, sample.behavior_version), (1, 3))
        self.assertIsNone(trajectory_sample(19, payload, 5))

    def test_rejects_lost_policy_versions(self):
        data = dict(prompt_ids=[10], response_ids=[1, 2], loss_mask=[1, 1],
                    rollout_logprobs=[-.5, -.5], reward=[0, 1], versions=[0])
        with self.assertRaisesRegex(ValueError, "behavior versions"):
            trajectory_sample(0, data, 3)


class ProgressTests(unittest.TestCase):
    def test_resume_allows_only_the_opted_in_pack_cap_change(self):
        from accerl_agent.endless.train import check_resume_identity, config_digest

        config = dict(max_sequences_per_pack=0, train_token_budget=18432)
        identity = dict(config_sha256=config_digest(config), parquet_sha256="data", protocol="protocol")
        capped = dict(identity, config_sha256=config_digest(dict(config, max_sequences_per_pack=4)))
        self.assertFalse(check_resume_identity(identity, identity, config, None))
        self.assertTrue(check_resume_identity(capped, identity, config, 4))
        with self.assertRaisesRegex(RuntimeError, "configuration or dataset changed"):
            check_resume_identity(capped, identity, config, None)
        for mismatched in (
            dict(capped, parquet_sha256="different"),
            dict(capped, protocol="different"),
            dict(capped, config_sha256=config_digest(dict(config, max_sequences_per_pack=4,
                                                         train_token_budget=8192))),
        ):
            with self.assertRaisesRegex(RuntimeError, "configuration or dataset changed"):
                check_resume_identity(mismatched, identity, config, 4)

    def test_sequence_has_16_samples_per_prompt_and_random_access_resume(self):
        ids = [str(i) for i in range(37)]
        sequence = EpisodeSequence(ids, 42)
        groups = [tuple(sequence.task(i) for i in range(start, start + 16)) for start in range(0, 512, 16)]
        self.assertEqual(len({g[0] for g in groups}), 32)
        self.assertTrue(all(len(set(g)) == 1 for g in groups))
        restarted = EpisodeSequence(ids, 42)
        for at in (0, 511, 512, CHECKPOINT_INTERVAL, 140799):
            self.assertEqual(sequence.task(at), restarted.task(at))

    def test_commit_keeps_three_and_detects_a_missing_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for multiplier in range(1, 5):
                n = multiplier * CHECKPOINT_INTERVAL
                stage = root / f".pending-{n}"
                stage.mkdir()
                (stage / "distributed").mkdir()
                (stage / "distributed/.metadata").write_bytes(b"state")
                (stage / "worker-0.pt").write_bytes(b"rng")
                (stage / "replay-0.pkl").write_bytes(b"buffer")
                state = Progress(completed=n, trained_ids={3, 4})
                commit_checkpoint(stage, root / checkpoint_name(n), state, {"freeze": "hash"})
            (root / ".pending-crash").mkdir()
            self.assertEqual(len(list(root.glob("episodes-*"))), 3)
            resolved = latest_checkpoint(root)
            self.assertEqual(resolved.name, checkpoint_name(10240))
            saved = Progress.from_json(read_checkpoint(resolved)["progress"])
            self.assertEqual(saved.trained_ids, {3, 4})
            (resolved / "worker-0.pt").unlink()
            with self.assertRaisesRegex(ValueError, "Checkpoint file missing"):
                latest_checkpoint(root)


class OptimizerTests(unittest.TestCase):
    def test_aligned_optimizer_uses_both_rates_and_skyrl_warmup(self):
        import torch
        from transformers import get_scheduler

        from accerl_agent.endless.train import training_arguments
        from accerl_agent.endless.workers import EndlessTrainWorker

        config = json.loads(Path(__file__).with_name("full-aligned.json").read_text())
        args = training_arguments(config)
        self.assertEqual(args.global_batch_size, 255)
        self.assertEqual(args.global_batch_size // args.fsdp_world_size, 85)
        self.assertEqual(args.min_replay_size_per_rank, 85)
        self.assertEqual(args.train_max_sequences_per_pack, 0)
        self.assertEqual(args.train_token_budget, 18432)
        self.assertEqual(args.weight_decay, 0.01)

        def optimizer():
            policy, value_head = (torch.nn.Parameter(torch.ones(1)) for _ in range(2))
            return torch.optim.AdamW(
                [{"params": [policy], "group_name": "policy", "lr": 5e-7},
                 {"params": [value_head], "group_name": "value_head", "lr": 1e-6}],
                weight_decay=args.weight_decay,
            )

        reference = optimizer()
        scheduler = get_scheduler("constant_with_warmup", reference, num_warmup_steps=20)
        worker = object.__new__(EndlessTrainWorker)
        worker.args = args
        worker.optimizer = optimizer()
        worker.optimizer_step = 0
        worker.trainable_parameter_list = [group["params"][0] for group in worker.optimizer.param_groups]
        worker._validate_fp32_gradients_once = mock.Mock()
        worker._require_finite_parameters = mock.Mock()
        worker._optimizer_precision_validated = False
        reference_params = [group["params"][0] for group in reference.param_groups]
        for _ in range(25):
            for parameter in worker.trainable_parameter_list + reference_params:
                parameter.grad = torch.ones_like(parameter)
            worker._finalize_optimizer_step()
            self.assertEqual(
                [group["lr"] for group in worker.optimizer.param_groups],
                [group["lr"] for group in reference.param_groups],
            )
            torch.nn.utils.clip_grad_norm_(reference_params, args.max_grad_norm, foreach=False)
            reference.step()
            scheduler.step()
        for actual, expected in zip(worker.trainable_parameter_list, reference_params):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
