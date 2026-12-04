"""CPU orchestration tests, run through framework_benchmark.runtime."""

from dataclasses import dataclass
from types import SimpleNamespace
import unittest
from unittest.mock import patch


@dataclass
class Generation:
    rollout_id: int
    complete: bool = False


class RolloutHarness:
    def __init__(self, cursor=0, stop_after=None):
        self.cursor = cursor
        self.learned_through = cursor - 1
        self.stop_after = stop_after
        self.events = []
        self.metrics = []
        self.pending = None
        self.checkpoint = None
        self.rollout_manager = SimpleNamespace(
            generate=SimpleNamespace(remote=self.generate),
            save=SimpleNamespace(remote=self.save_dataset),
        )
        self.actor = SimpleNamespace(
            async_train=self.train_actor,
            update_weights=self.publish,
            save_model=lambda rollout_id, force_sync: self.record_save('actor', rollout_id, force_sync),
        )
        self.critic = SimpleNamespace(
            async_train=self.train_critic,
            save_model=lambda rollout_id, force_sync: self.record_save('critic', rollout_id, force_sync),
        )

    def generate(self, rollout_id):
        if self.pending is not None or rollout_id != self.cursor:
            raise AssertionError(f'Unexpected generation {rollout_id} at dataset cursor {self.cursor}')
        self.events.append(('generate', rollout_id))
        self.pending = Generation(rollout_id)
        return self.pending

    def get(self, ref):
        if isinstance(ref, Generation):
            if not ref.complete:
                self.events.append(('generation_ready', ref.rollout_id))
                self.cursor += 1
                self.pending = None
                ref.complete = True
            return f'rollout-{ref.rollout_id}'
        return ref

    def wait(self, refs, *, fetch_local):
        self.events.append(('wait', refs[0].rollout_id))
        self.get(refs[0])
        return refs, []

    def train_critic(self, rollout_id, rollout):
        if rollout != f'rollout-{rollout_id}':
            raise AssertionError(f'Critic received the wrong batch for rollout {rollout_id}')
        self.events.append(('train_critic', rollout_id))
        return f'critic-values-{rollout_id}'

    def train_actor(self, rollout_id, rollout, *, external_data):
        if (rollout, external_data) != (f'rollout-{rollout_id}', f'critic-values-{rollout_id}'):
            raise AssertionError(f'Actor received the wrong batch or critic values for rollout {rollout_id}')
        self.events.append(('train_actor', rollout_id))
        self.learned_through = rollout_id
        if rollout_id == self.stop_after:
            self.args._full_ppo_stop_requested = True

    def publish(self):
        if self.pending is not None:
            raise AssertionError('Published actor weights while generation was in progress')
        self.events.append(('publish', self.learned_through))

    def record_save(self, role, rollout_id, force_sync):
        self.events.append((f'save_{role}', rollout_id, force_sync))

    def save_dataset(self, rollout_id):
        # A real save request would queue behind a pending generation on Ray's
        # serial rollout actor and persist the resulting, advanced cursor.
        if self.pending is not None:
            self.get(self.pending)
        self.events.append(('save_dataset', rollout_id, self.cursor))
        self.checkpoint = (rollout_id, self.cursor)

    def commit(self, args, rollout_id):
        self.events.append(('commit', rollout_id))

    def log(self, args, metrics, *, step_key):
        self.metrics.append((metrics[step_key], metrics['async/policy_lag_rollouts']))

    def run(self, driver, **overrides):
        args = dict(
            num_rollout=3, start_rollout_id=0, eval_interval=None, skip_eval_before_train=False,
            num_critic_only_steps=0, save_interval=None, save_full_ppo_checkpoint=True,
            rollout_global_dataset=True, update_weights_interval=1,
            wandb_always_use_train_step=False,
        )
        self.args = SimpleNamespace(**(args | overrides))
        with (
            patch.object(driver.ray, 'get', self.get),
            patch.object(driver.ray, 'wait', self.wait),
            patch.object(driver, 'commit_full_ppo_checkpoint', self.commit),
            patch.object(driver, 'log', self.log),
        ):
            driver._run_rollouts(self.args, self.rollout_manager, self.actor, self.critic, None)


class AsyncSlimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from framework_benchmark import slime_async_train
        except ModuleNotFoundError as exc:
            if exc.name == 'slime':
                raise unittest.SkipTest('Run via framework_benchmark.runtime for the Slime environment') from exc
            raise
        cls.driver = slime_async_train

    def test_next_rollout_overlaps_with_learning_and_finishes_before_weight_sync(self):
        run = RolloutHarness()
        run.run(self.driver)

        self.assertEqual(run.events[:7], [
            ('generate', 0), ('generation_ready', 0), ('generate', 1),
            ('train_critic', 0), ('train_actor', 0), ('wait', 1), ('generation_ready', 1),
        ])
        self.assertEqual(run.events[7], ('publish', 0))
        self.assertEqual(run.metrics, [(0, 0), (1, 1), (2, 1)])

    def test_scheduled_checkpoint_saves_cursor_before_submitting_next_rollout(self):
        run = RolloutHarness()
        run.run(self.driver, num_rollout=4, save_interval=2)

        checkpoint_events = [
            event for event in run.events if event[0].startswith('save_') or event[0] == 'commit'
        ]
        self.assertEqual(checkpoint_events, [
            ('save_actor', 1, True), ('save_critic', 1, True), ('save_dataset', 1, 2), ('commit', 1),
            ('save_actor', 3, True), ('save_critic', 3, True), ('save_dataset', 3, 4), ('commit', 3),
        ])
        self.assertLess(run.events.index(('commit', 1)), run.events.index(('generate', 2)))
        self.assertEqual(run.metrics, [(0, 0), (1, 1), (2, 0), (3, 1)])

    def test_interruption_drains_prefetch_and_resume_consumes_saved_cursor(self):
        interrupted = RolloutHarness(stop_after=0)
        interrupted.run(self.driver, num_rollout=4)

        self.assertIn(('train_actor', 1), interrupted.events)
        self.assertNotIn(('generate', 2), interrupted.events)
        self.assertIn(('commit', 1), interrupted.events)
        self.assertEqual(interrupted.checkpoint, (1, 2))

        last_trained, cursor = interrupted.checkpoint
        resumed = RolloutHarness(cursor=cursor)
        resumed.run(self.driver, start_rollout_id=last_trained + 1, num_rollout=4)
        self.assertEqual(resumed.events[0], ('generate', 2))
        self.assertEqual(resumed.metrics, [(2, 0), (3, 1)])
        self.assertEqual(resumed.checkpoint, (3, 4))


if __name__ == '__main__':
    unittest.main()
