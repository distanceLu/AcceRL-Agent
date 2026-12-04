"""CPU coverage of complete PPO checkpoint publication and recovery."""

import __future__
import ast
import copy
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import types
import unittest
import warnings
from unittest import mock

import torch
import torch.distributed.checkpoint as dcp

from framework_benchmark import slime_full_ppo_checkpoint as checkpoint
from framework_benchmark.runtime import SLIME


class FullPPOCheckpointTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="slime-full-ppo-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "checkpoints"

    def args(self, **overrides):
        values = dict(
            save_full_ppo_checkpoint=True, save=str(self.root), load=None,
            train_backend="megatron", advantage_estimator="ppo", use_critic=True,
            rollout_global_dataset=True, save_total_limit=1, save_interval=100,
            save_retain_interval=None, no_save_optim=False, no_save_rng=False,
            no_load_optim=False, no_load_rng=False, finetune=False,
            ckpt_step=None, start_rollout_id=None, async_save=False,
            release_train=False, megatron_config_path=None,
        )
        values.update(overrides)
        args = SimpleNamespace(**values)
        checkpoint.validate_full_ppo_checkpoint_args(args)
        return args

    def role(self, args, iteration, role, *, optimizer=True, rng=True, rows=None):
        """Write a tiny real torch_dist checkpoint with the role's head shape."""
        role_root = Path(checkpoint.generation_save_dir(args, role, iteration))
        directory = role_root / f"iter_{iteration:07d}"
        directory.mkdir(parents=True)
        state = {
            "output_layer.weight": torch.zeros((rows if rows is not None else (8 if role == "actor" else 1), 4)),
        }
        if role == "critic":
            state["output_layer.bias"] = torch.zeros(1)
        if optimizer:
            state["optimizer.state.exp_avg"] = torch.ones(2)
        if rng:
            state["rng_state"] = {"python": (1, 2, 3)}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dcp.save(state, checkpoint_id=directory)
        torch.save(
            {"iteration": iteration, "opt_param_scheduler": {"num_steps": iteration + 1}},
            directory / "common.pt",
        )
        (directory / "metadata.json").write_text(json.dumps({
            "sharded_backend": "torch_dist", "sharded_backend_version": 1,
            "common_backend": "torch", "common_backend_version": 1,
        }))
        (role_root / "latest_checkpointed_iteration.txt").write_text(str(iteration))
        return directory

    def dataset(self, iteration):
        path = self.root / "rollout" / f"global_dataset_state_dict_{iteration}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"sample_offset": 192 * (iteration + 1), "epoch_id": 1}, path)
        return path

    def generation(self, args, iteration, *, commit=True):
        roles = [self.role(args, iteration, role) for role in ("actor", "critic")]
        self.dataset(iteration)
        if commit:
            checkpoint.commit_full_ppo_checkpoint(args, iteration)
        return roles

    def test_publishes_both_roles_dataset_and_latest_manifest_before_resume(self):
        args = self.args()
        self.generation(args, 799)
        manifest = json.loads((self.root / "latest_complete.json").read_text())
        self.assertEqual(manifest["iteration"], 799)
        self.assertEqual(manifest["generation"], "iter_0000799")
        generation = self.root / manifest["generation"]
        self.assertEqual((generation / "latest_checkpointed_iteration.txt").read_text().strip(), "799")
        self.assertTrue((generation / "rollout/global_dataset_state_dict_799.pt").is_file())
        resumed = self.args(load=str(self.root))
        self.assertEqual(Path(resumed.load), generation)
        self.assertEqual(resumed.start_rollout_id, 800)
        for role in ("actor", "critic"):
            role_args = checkpoint.full_ppo_role_args(resumed, role)
            self.assertEqual(Path(role_args.load), generation / role)
            self.assertIsNone(role_args.ckpt_step)
            self.assertFalse(role_args.finetune)
            self.assertFalse(role_args.no_load_optim)
            self.assertFalse(role_args.no_load_rng)
            self.assertIsNone(role_args.save_total_limit)

    def test_incomplete_new_generation_preserves_previous_pair_and_resume_point(self):
        args = self.args()
        previous_roles = self.generation(args, 99)
        self.role(args, 199, "actor")
        self.dataset(199)
        with self.assertRaises((ValueError, RuntimeError, FileNotFoundError)):
            checkpoint.commit_full_ppo_checkpoint(args, 199)
        self.assertTrue(all(path.is_dir() for path in previous_roles))
        resumed = self.args(load=str(self.root))
        self.assertEqual(resumed.start_rollout_id, 100)
        self.assertEqual(Path(resumed.load), self.root / "iter_0000099")

    def test_retains_only_latest_complete_generation_after_both_roles_commit(self):
        args = self.args()
        previous = self.generation(args, 99)
        current = self.generation(args, 199)
        self.assertTrue(all(path.is_dir() for path in current))
        self.assertTrue(all(not path.exists() for path in previous))
        self.assertFalse((self.root / "iter_0000099").exists())
        self.assertEqual(self.args(load=str(self.root)).start_rollout_id, 200)

    def test_iteration_zero_remains_pinned_despite_newer_partial_generation(self):
        args = self.args()
        self.generation(args, 0)
        self.role(args, 1, "actor")
        resumed = self.args(load=str(self.root))
        self.assertEqual(resumed.start_rollout_id, 1)
        self.assertEqual(Path(resumed.load), self.root / "iter_0000000")
        role_args = checkpoint.full_ppo_role_args(resumed, "actor")
        self.assertEqual(Path(role_args.load), self.root / "iter_0000000/actor")

    def test_missing_dataset_cannot_publish_new_generation_or_remove_previous(self):
        args = self.args()
        previous = self.generation(args, 99)
        for role in ("actor", "critic"):
            self.role(args, 199, role)
        with self.assertRaises((ValueError, RuntimeError, FileNotFoundError)):
            checkpoint.commit_full_ppo_checkpoint(args, 199)
        self.assertTrue(all(path.is_dir() for path in previous))
        self.assertEqual(self.args(load=str(self.root)).start_rollout_id, 100)

    def test_role_shape_checks_reject_critic_overwriting_actor(self):
        args = self.args()
        self.role(args, 799, "actor", rows=1)
        self.role(args, 799, "critic")
        self.dataset(799)
        with self.assertRaises((ValueError, RuntimeError)):
            checkpoint.commit_full_ppo_checkpoint(args, 799)
        self.assertFalse((self.root / "latest_complete.json").exists())

    def test_role_checkpoint_requires_optimizer_and_rng_state(self):
        for missing in ("optimizer", "rng"):
            with self.subTest(missing=missing), tempfile.TemporaryDirectory(prefix="slime-incomplete-state-") as directory:
                original_root = self.root
                self.root = Path(directory) / "checkpoints"
                try:
                    args = self.args()
                    self.role(args, 99, "actor", **{missing: False})
                    self.role(args, 99, "critic")
                    self.dataset(99)
                    with self.assertRaises((ValueError, RuntimeError)):
                        checkpoint.commit_full_ppo_checkpoint(args, 99)
                    self.assertFalse((self.root / "latest_complete.json").exists())
                finally:
                    self.root = original_root

    def test_legacy_shared_checkpoint_is_not_mistaken_for_complete_ppo_state(self):
        self.root.mkdir()
        (self.root / "latest_checkpointed_iteration.txt").write_text("799")
        (self.root / "iter_0000799").mkdir()
        with self.assertRaises((ValueError, RuntimeError, FileNotFoundError)):
            self.args(load=str(self.root))

    def test_disabled_mode_leaves_existing_arguments_unchanged(self):
        args = SimpleNamespace(save_full_ppo_checkpoint=False, save="/unchanged", load=None)
        before = copy.deepcopy(vars(args))
        checkpoint.validate_full_ppo_checkpoint_args(args)
        self.assertEqual(vars(args), before)

    def test_role_save_context_restores_arguments_after_failed_write(self):
        args = self.args()
        before = args.save, args.save_total_limit
        with self.assertRaisesRegex(OSError, "disk write failed"):
            with checkpoint.full_ppo_save_context(args, "actor", 799):
                self.assertEqual(Path(args.save), Path(checkpoint.generation_save_dir(args, "actor", 799)))
                self.assertIsNone(args.save_total_limit)
                raise OSError("disk write failed")
        self.assertEqual((args.save, args.save_total_limit), before)

    def test_missing_or_truncated_shard_never_replaces_previous_complete_pair(self):
        args = self.args()
        previous = self.generation(args, 99)
        for iteration, remove in ((199, False), (299, True)):
            with self.subTest(remove=remove):
                roles = self.generation(args, iteration, commit=False)
                shard = next(roles[1].glob("*.distcp"))
                if remove:
                    shard.unlink()
                else:
                    shard.write_bytes(b"")
                with self.assertRaisesRegex(ValueError, "truncated"):
                    checkpoint.commit_full_ppo_checkpoint(args, iteration)
                self.assertTrue(all(path.is_dir() for path in previous))
                self.assertEqual(self.args(load=str(self.root)).start_rollout_id, 100)

    def test_full_mode_rejects_partial_save_and_resume_reset_flags(self):
        for flag in ("no_save_optim", "no_save_rng"):
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                self.args(**{flag: True})
        args = self.args()
        self.generation(args, 799)
        for flag in ("finetune", "no_load_optim", "no_load_rng"):
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                self.args(load=str(self.root), **{flag: True})
        with self.assertRaises(ValueError):
            self.args(load=str(self.root), start_rollout_id=799)

    def test_role_load_override_cannot_escape_the_committed_pair(self):
        args = self.args()
        self.generation(args, 799)
        resumed = self.args(load=str(self.root))
        resumed.load = "/tmp/unrelated-role-override"
        for role in ("actor", "critic"):
            role_args = checkpoint.full_ppo_role_args(resumed, role)
            self.assertEqual(Path(role_args.load), self.root / "iter_0000799" / role)

    def test_role_overrides_cannot_disable_complete_save_or_reset_resume_state(self):
        args = self.args()
        for flag in ("no_save_optim", "no_save_rng"):
            with self.subTest(flag=flag):
                overridden = copy.deepcopy(args)
                setattr(overridden, flag, True)
                with self.assertRaises(ValueError):
                    checkpoint.full_ppo_role_args(overridden, "actor")
        self.generation(args, 799)
        resumed = self.args(load=str(self.root))
        for field, value in (("finetune", True), ("no_load_optim", True), ("no_load_rng", True), ("ckpt_step", 99)):
            with self.subTest(field=field):
                overridden = copy.deepcopy(resumed)
                setattr(overridden, field, value)
                with self.assertRaises(ValueError):
                    checkpoint.full_ppo_role_args(overridden, "critic")

    def test_base_and_role_overrides_require_supported_checkpoint_format(self):
        with self.assertRaises(ValueError):
            self.args(ckpt_format="torch")
        args = self.args(ckpt_format="torch_dist")
        args.ckpt_format = "torch"
        with self.assertRaises(ValueError):
            checkpoint.full_ppo_role_args(args, "critic")

    def test_signal_handlers_request_boundary_save_and_are_restored_after_failure(self):
        args = self.args()
        originals = {signum: object() for signum in (checkpoint.signal.SIGINT, checkpoint.signal.SIGTERM)}
        handlers = dict(originals)

        def signal_handler(signum, callback):
            previous = handlers[signum]
            handlers[signum] = callback
            return previous

        def train(runtime_args):
            self.assertFalse(runtime_args._full_ppo_stop_requested)
            handlers[checkpoint.signal.SIGTERM](checkpoint.signal.SIGTERM, None)
            self.assertTrue(runtime_args._full_ppo_stop_requested)
            raise RuntimeError("injected training failure")

        with mock.patch.object(checkpoint.signal, "signal", side_effect=signal_handler), \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "injected training"):
            checkpoint.handle_checkpoint_signals(train)(args)
        self.assertEqual(handlers, originals)


def _load_function(path, name, namespace):
    tree = ast.parse(path.read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    function.decorator_list = []
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec",
                 flags=__future__.annotations.compiler_flag), namespace)
    return namespace[name]


@unittest.skipUnless((SLIME / "train.py").is_file(), "Slime checkout unavailable")
class FullPPOTrainingLoopTests(unittest.TestCase):
    def driver(self, *, warmup=0, steps=1, interval=100, stop_at=None, fail_role=None, enabled=True):
        """Run the actual Slime loop with CPU stand-ins for Ray/model groups."""
        events = []
        args = SimpleNamespace(
            release_train=False, offload_rollout=False, offload_train=True,
            check_weight_update_equal=False, eval_interval=None, skip_eval_before_train=True,
            num_rollout=steps, start_rollout_id=0, use_critic=True,
            num_critic_only_steps=warmup, save_interval=interval,
            save_full_ppo_checkpoint=enabled, rollout_global_dataset=True,
        )

        class ModelGroup:
            def __init__(self, role):
                self.role = role

            def update_weights(self):
                events.append(("update", self.role))

            def async_train(self, rollout_id, *unused, **kwargs):
                events.append(("train", self.role, rollout_id))
                return []

            def save_model(self, rollout_id, *, force_sync):
                events.append(("save", self.role, rollout_id, force_sync))
                if fail_role == self.role:
                    raise OSError("injected checkpoint write failure")

        def generate(rollout_id):
            events.append(("generate", rollout_id))
            if rollout_id == stop_at:
                args._full_ppo_stop_requested = True
            return None

        manager = SimpleNamespace(
            generate=SimpleNamespace(remote=generate),
            save=SimpleNamespace(remote=lambda iteration: events.append(("dataset", iteration))),
            dispose=SimpleNamespace(remote=lambda: events.append(("dispose",))),
        )
        actor, critic = ModelGroup("actor"), ModelGroup("critic")
        namespace = dict(
            ray=SimpleNamespace(get=lambda value: value), configure_logger=lambda: None,
            create_placement_groups=lambda args: {"rollout": None}, init_tracking=lambda args: None,
            create_rollout_manager=lambda args, placement: (manager, None),
            create_training_models=lambda args, placements, manager: (actor, critic),
            commit_full_ppo_checkpoint=lambda args, iteration: events.append(("commit", iteration)),
            finish_tracking=lambda args: events.append(("finish",)),
        )
        namespace["should_run_periodic_action"] = _load_function(
            SLIME / "slime/utils/misc.py", "should_run_periodic_action", {},
        )
        train = _load_function(SLIME / "train.py", "train", namespace)
        return train, args, events

    def test_both_role_saves_are_synchronous_and_complete_before_dataset_and_publication(self):
        train, args, events = self.driver()
        train(args)
        writes = [event for event in events if event[0] in ("save", "dataset", "commit")]
        self.assertEqual(writes, [
            ("save", "actor", 0, True), ("save", "critic", 0, True),
            ("dataset", 0), ("commit", 0),
        ])

    def test_critic_warmup_still_saves_actor_state_for_a_complete_pair(self):
        train, args, events = self.driver(warmup=10)
        train(args)
        self.assertNotIn(("train", "actor", 0), events)
        self.assertIn(("save", "actor", 0, True), events)
        self.assertIn(("save", "critic", 0, True), events)
        self.assertIn(("commit", 0), events)

    def test_failed_role_save_never_publishes_checkpoint_or_advances_dataset(self):
        for role in ("actor", "critic"):
            with self.subTest(role=role):
                train, args, events = self.driver(fail_role=role)
                with self.assertRaisesRegex(OSError, "injected checkpoint"):
                    train(args)
                self.assertFalse(any(event[0] in ("dataset", "commit") for event in events))

    def test_final_noninterval_rollout_saves_a_complete_checkpoint(self):
        train, args, events = self.driver(steps=3, interval=100)
        train(args)
        self.assertEqual([event for event in events if event[0] == "commit"], [("commit", 2)])
        self.assertEqual([event for event in events if event[0] == "generate"], [
            ("generate", 0), ("generate", 1), ("generate", 2),
        ])

    def test_stop_request_finishes_current_update_and_saves_before_disposing(self):
        train, args, events = self.driver(steps=4, interval=100, stop_at=0)
        train(args)
        self.assertEqual([event for event in events if event[0] == "generate"], [("generate", 0)])
        self.assertLess(events.index(("train", "actor", 0)), events.index(("save", "actor", 0, True)))
        self.assertLess(events.index(("commit", 0)), events.index(("dispose",)))
        self.assertEqual(events[-1], ("finish",))

    def test_disabled_mode_preserves_existing_warmup_save_behavior(self):
        train, args, events = self.driver(warmup=10, enabled=False)
        train(args)
        self.assertNotIn(("save", "actor", 0, True), events)
        self.assertIn(("save", "critic", 0, True), events)
        self.assertFalse(any(event[0] == "commit" for event in events))


@unittest.skipUnless((SLIME / "train.py").is_file(), "Slime checkout unavailable")
class FullPPOWorkerSaveTests(unittest.TestCase):
    setUp = FullPPOCheckpointTests.setUp
    args = FullPPOCheckpointTests.args

    def test_async_worker_finishes_write_inside_generation_context(self):
        args = self.args()
        args.debug_rollout_only = False
        args.offload_train = False
        args.async_save = True
        args.save_hf = None
        worker = SimpleNamespace(
            args=args, role="actor", model=object(), optimizer=object(), opt_param_scheduler=object(),
        )
        events = []

        def save(*unused):
            events.append(("save", args.save, args.save_total_limit))

        source = SLIME / "slime/backends/megatron_utils/actor.py"
        tree = ast.parse(source.read_text())
        actor = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MegatronTrainRayActor")
        method = next(node for node in actor.body if isinstance(node, ast.FunctionDef) and node.name == "save_model")
        method.decorator_list = []
        namespace = dict(save=save, full_ppo_save_context=checkpoint.full_ppo_save_context)
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec",
                     flags=__future__.annotations.compiler_flag), namespace)
        package = types.ModuleType("megatron")
        package.__path__ = []
        training = types.ModuleType("megatron.training")
        training.__path__ = []
        async_utils = types.ModuleType("megatron.training.async_utils")
        async_utils.maybe_finalize_async_save = lambda **kwargs: events.append(("finalize", args.save, kwargs))
        with mock.patch.dict(sys.modules, {
            "megatron": package, "megatron.training": training,
            "megatron.training.async_utils": async_utils,
        }):
            namespace["save_model"](worker, 799, force_sync=False)
        generation_role = checkpoint.generation_save_dir(args, "actor", 799)
        self.assertEqual(events, [
            ("finalize", str(self.root), {"blocking": True}),
            ("save", generation_role, None),
            ("finalize", generation_role, {"blocking": True}),
        ])
        self.assertEqual(args.save, str(self.root))


if __name__ == "__main__":
    unittest.main()
