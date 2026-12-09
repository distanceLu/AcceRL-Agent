"""Exercise production TextWorld dispatch on CPU without starting Ray or a model."""

import __future__
import argparse
import ast
import asyncio
from collections import deque
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace
import unittest
from unittest import mock
import uuid

from accerl_agent.textworld_game_scheduler import ShuffledGameQueue
from accerl_agent.textworld_reward_stats import (
    ACTION_REWARD_METRICS_PREFIX, ActionRewardStats, summarize_action_rewards,
)


SOURCE = Path(__file__).with_name("agent_textworld.py")


def production_dispatch():
    """Use the actual actor methods, replacing only infrastructure boundaries."""
    wanted = {
        "StatsActor", "TextWorldStepRecord", "TextWorldTrajectoryState",
        "TextWorldGameSchedulerActor", "TextWorldRolloutWorkerActor",
        "_textworld_score", "_textworld_max_score",
    }
    nodes = [node for node in ast.parse(SOURCE.read_text()).body
             if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in wanted]
    if {node.name for node in nodes} != wanted:
        raise AssertionError("Production TextWorld dispatch definitions are missing")
    for node in nodes:
        if isinstance(node, ast.ClassDef) and node.name in {"StatsActor", "TextWorldGameSchedulerActor"}:
            node.decorator_list = []
    namespace = dict(
        __name__=__name__, argparse=argparse, asyncio=asyncio, dataclass=dataclass, field=field,
        deque=deque, math=math, os=os, time=time, uuid=uuid,
        ShuffledGameQueue=ShuffledGameQueue,
        ACTION_REWARD_METRICS_PREFIX=ACTION_REWARD_METRICS_PREFIX,
        ActionRewardStats=ActionRewardStats, summarize_action_rewards=summarize_action_rewards,
    )
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec",
                 flags=__future__.annotations.compiler_flag), namespace)
    return namespace


def remote_method(function):
    return SimpleNamespace(remote=mock.Mock(side_effect=function))


def action_record(length, *, reward=0.0, executed_in_env=False, stop_reason="stop"):
    return SimpleNamespace(
        reward=reward, executed_in_env=executed_in_env,
        training_result=SimpleNamespace(output_tokens=[201] * length, stop_reason=stop_reason),
    )


class FakeEnvironment:
    def __init__(self, game, maximum):
        self.game = game
        self.maximum = maximum
        self.closed = False
        self.seeds = []

    def reset(self):
        return self.game, {"max_score": self.maximum, "score": self.maximum / 2}

    def seed(self, value):
        self.seeds.append(value)

    def close(self):
        self.closed = True


class FakeGym:
    def __init__(self, games):
        self.env_to_game = {"env:" + game: game for game in games}
        self.maxima = {game: 2 ** (index + 1) for index, game in enumerate(games)}
        self.created = []

    def make(self, env_id):
        game = self.env_to_game[env_id]
        env = FakeEnvironment(game, self.maxima[game])
        self.created.append(env)
        return env


class TextWorldGameDispatchTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.production = production_dispatch()

    def setUp(self):
        # Tests never emit benchmark files if the invoking shell enables them.
        self.environment = mock.patch.dict(os.environ, {"TW_EVENT_DIR": ""})
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.games = [f"game-{index:02}.z8" for index in range(32)]
        self.gym = FakeGym(self.games)
        self.production["textworld"] = SimpleNamespace(gym=self.gym)

    def worker(self, *, algorithm="ppo", worker_id=0, scheduler=None, games=None):
        worker_class = self.production["TextWorldRolloutWorkerActor"]
        worker = worker_class.__new__(worker_class)
        worker.args = SimpleNamespace(
            rl_algorithm=algorithm, rollout_batch_size=8, grpo_group_size=3,
            rollout_batch_delay_seconds=0.0,
            tw_max_episode_steps=2, ppo_gae_mode="jit", seed=42,
        )
        worker.worker_id = worker_id
        worker.game_files = self.games if games is None else list(games)
        worker.game_env_ids = {game: "env:" + game for game in worker.game_files}
        worker.game_scheduler = scheduler
        worker.infer_actor = SimpleNamespace()
        worker.research = None
        worker.stop_requested = asyncio.Event()
        worker.inference_wait_started_at = None
        worker.begin_diagnostics_interval()
        worker.stats = self.production["StatsActor"](192, 600)
        worker.stats_actor = SimpleNamespace(
            add_textworld_episode=remote_method(worker.stats.add_textworld_episode),
        )
        worker.replay_buffer = SimpleNamespace(add_samples=remote_method(lambda samples: None))
        worker._initial_transcript_ids = lambda obs, infos: [1, 2]
        worker.observed_batches = []

        async def finish(states):
            worker.observed_batches.append(list(states))
            for state in states:
                state.done = True
                state.termination_reason = "history_limit"
                state.environment_steps = 1
                state.step_records.append(action_record(2, reward=0.25, executed_in_env=True))
            return 0

        worker._run_textworld_step_batch = finish
        worker._build_textworld_episode_rl_sample = mock.Mock(
            side_effect=lambda *, state, algorithm: SimpleNamespace(
                game=state.env.game, response_spans=((2, 4),), response_rewards=(0.0, -0.5),
            ),
        )
        worker._build_valid_grpo_group_samples = mock.Mock(
            side_effect=lambda states: [SimpleNamespace(game=state.env.game) for state in states],
        )
        return worker

    async def test_mixed_game_batch_builds_independent_environments_and_own_score_maxima(self):
        worker = self.worker()
        batch = self.games[:8]
        await worker._run_textworld_batch(batch)

        self.assertEqual([env.game for env in self.gym.created], batch)
        states = worker.observed_batches[0]
        self.assertEqual(len({id(state.env) for state in states}), 8)
        self.assertEqual([state.obs for state in states], batch)
        self.assertEqual([state.env.game for state in states], batch)
        reported = worker.stats_actor.add_textworld_episode.remote.call_args_list
        self.assertEqual([call.args[2] for call in reported],
                         [self.gym.maxima[game] for game in batch])
        # Unequal game maxima must not all reuse the first game's denominator.
        stats = worker.stats.get_stats()
        self.assertEqual(stats["tw_normalized_score"], .5)
        self.assertEqual(stats["tw_reward_mean"], .25)
        self.assertEqual(stats["TextWorld/ActionReward/base/positive_reward_ratio"], 1.0)
        self.assertEqual(stats["TextWorld/ActionReward/train/positive_reward_ratio"], 0.0)
        self.assertEqual(stats["TextWorld/ActionReward/train/nonzero_reward_ratio"], 1.0)
        self.assertEqual(worker.interval_episode_count, 8)
        self.assertEqual(worker.interval_history_limit_count, 8)
        self.assertEqual(worker.interval_environment_steps_sum, 8)
        samples = worker.replay_buffer.add_samples.remote.call_args.args[0]
        self.assertEqual([sample.game for sample in samples], batch)
        worker._build_valid_grpo_group_samples.assert_not_called()
        self.assertTrue(all(env.closed for env in self.gym.created))

    async def test_dropped_ppo_trajectory_only_reports_base_action_rewards(self):
        worker = self.worker()
        worker._build_textworld_episode_rl_sample = mock.Mock(return_value=None)
        finish = worker._run_textworld_step_batch

        async def finish_with_unexecuted_attempts(states):
            active_count = await finish(states)
            for state in states:
                state.step_records.extend([
                    action_record(1, reward=-0.5),
                    action_record(1, stop_reason="abort"),
                ])
            return active_count

        worker._run_textworld_step_batch = finish_with_unexecuted_attempts
        await worker._run_textworld_batch(self.games[:1])

        stats = worker.stats.get_stats()
        self.assertEqual(stats["tw_reward_mean"], -0.25)
        self.assertEqual(stats["TextWorld/ActionReward/base/episode_length"], 1.0)
        self.assertEqual(stats["TextWorld/ActionReward/base/positive_reward_ratio"], 1.0)
        self.assertNotIn("TextWorld/ActionReward/train/episode_length", stats)
        worker.replay_buffer.add_samples.remote.assert_not_called()

    def test_ppo_action_metrics_use_only_env_call_rewards_in_span_order(self):
        worker = self.worker()
        state = SimpleNamespace(step_records=[
            action_record(2, executed_in_env=True),
            action_record(1),
            action_record(2, stop_reason="abort"),
            action_record(0),
            action_record(3, executed_in_env=True),
            action_record(1, executed_in_env=True),
        ])
        sample = SimpleNamespace(
            response_spans=((2, 4), (8, 9), (14, 17), (19, 20)),
            response_rewards=(0.0, -0.5, 9.0, 0.0, 0.0, 0.0, 1.0),
        )
        stats = worker._ppo_environment_action_reward_stats(state, sample)
        self.assertEqual(stats.action_count, 3)
        self.assertEqual(stats.nonzero_reward_count, 2)
        self.assertEqual(stats.positive_reward_count, 1)
        self.assertEqual(stats.first_positive_reward_step, 3)
        self.assertEqual(stats.reward_gap_sum, 1)

    async def test_fast_worker_claims_next_shared_batch_before_slow_worker_finishes(self):
        scheduler = self.production["TextWorldGameSchedulerActor"](self.games, 42)
        claims = []

        async def claim(size):
            batch = scheduler.get_batch(size)
            claims.append((asyncio.current_task().get_name(), batch))
            return batch

        handle = SimpleNamespace(get_batch=SimpleNamespace(remote=mock.AsyncMock(side_effect=claim)))
        slow = self.worker(worker_id=0, scheduler=handle)
        fast = self.worker(worker_id=1, scheduler=handle)
        slow_started = asyncio.Event()
        release_slow = asyncio.Event()
        fast_batches = []

        async def slow_batch(games):
            slow_started.set()
            await release_slow.wait()

        async def fast_batch(games):
            fast_batches.append(games)
            if len(fast_batches) == 2:
                await fast.stop()

        slow._run_textworld_batch = slow_batch
        fast._run_textworld_batch = fast_batch
        slow_task = asyncio.create_task(slow.run(), name="slow")
        fast_task = None
        try:
            await asyncio.wait_for(slow_started.wait(), timeout=2)
            fast_task = asyncio.create_task(fast.run(), name="fast")
            fast_result = await asyncio.wait_for(fast_task, timeout=2)
            self.assertFalse(slow_task.done())
            self.assertEqual([name for name, _ in claims], ["slow", "fast", "fast"])
            allocated = [game for _, batch in claims for game in batch]
            self.assertEqual(len(allocated), 24)
            self.assertEqual(len(set(allocated)), 24)
            self.assertTrue(all(len(set(batch)) == 8 for _, batch in claims))
            self.assertEqual(scheduler.queue.dispatched, 24)
            self.assertEqual(fast_result, {"batches": 2, "episodes": 16})
            await slow.stop()
            release_slow.set()
            self.assertEqual(await asyncio.wait_for(slow_task, timeout=2),
                             {"batches": 1, "episodes": 8})
        finally:
            release_slow.set()
            for task in (slow_task, fast_task):
                if task is not None and not task.done():
                    task.cancel()
            await asyncio.gather(*(task for task in (slow_task, fast_task) if task is not None),
                                 return_exceptions=True)

    async def test_partial_epoch_batch_reports_actual_episode_count(self):
        games = self.games[:10]
        scheduler = self.production["TextWorldGameSchedulerActor"](games, 42)

        async def claim(size):
            return scheduler.get_batch(size)

        worker = self.worker(scheduler=SimpleNamespace(
            get_batch=SimpleNamespace(remote=mock.AsyncMock(side_effect=claim)),
        ))
        batches = []

        async def complete(games):
            batches.append(games)
            if len(batches) == 2:
                await worker.stop()

        worker._run_textworld_batch = complete
        result = await worker.run()
        self.assertEqual([len(batch) for batch in batches], [8, 2])
        self.assertEqual(set(game for batch in batches for game in batch), set(games))
        self.assertEqual(result, {"batches": 2, "episodes": 10})

    async def test_stop_interrupts_delay_before_next_rollout_batch(self):
        claim = mock.AsyncMock(return_value=self.games[:8])
        worker = self.worker(scheduler=SimpleNamespace(
            get_batch=SimpleNamespace(remote=claim),
        ))
        worker.args.rollout_batch_delay_seconds = 60.0
        worker._run_textworld_batch = mock.AsyncMock()
        waiting = asyncio.Event()
        wait_for_stop = worker.stop_requested.wait

        async def track_wait():
            waiting.set()
            return await wait_for_stop()

        worker.stop_requested.wait = track_wait
        work = asyncio.create_task(worker.run())
        try:
            await asyncio.wait_for(waiting.wait(), timeout=2)
            claim.assert_awaited_once_with(8)
            self.assertFalse(work.done())
        finally:
            await worker.stop()
            result = await asyncio.wait_for(work, timeout=2)
        self.assertEqual(result, {"batches": 1, "episodes": 8})

    async def test_grpo_group_remains_same_game_and_does_not_claim_ppo_queue(self):
        scheduler = SimpleNamespace(get_batch=SimpleNamespace(remote=mock.AsyncMock(
            side_effect=AssertionError("GRPO must preserve its per-game group"),
        )))
        worker = self.worker(algorithm="grpo", worker_id=2, scheduler=scheduler)
        finish = worker._run_textworld_step_batch

        async def finish_and_stop(states):
            result = await finish(states)
            await worker.stop()
            return result

        worker._run_textworld_step_batch = finish_and_stop
        result = await worker.run()
        self.assertEqual([env.game for env in self.gym.created], [self.games[2]] * 3)
        group = worker._build_valid_grpo_group_samples.call_args.args[0]
        self.assertEqual([state.env.game for state in group], [self.games[2]] * 3)
        self.assertEqual(result, {"batches": 1, "episodes": 3})
        scheduler.get_batch.remote.assert_not_called()
        worker._build_textworld_episode_rl_sample.assert_not_called()
        self.assertTrue(all(env.closed for env in self.gym.created))

    async def test_independent_evaluation_visits_fixed_games_without_consuming_queue(self):
        worker = self.worker(games=self.games[:3])
        worker.game_scheduler = SimpleNamespace(get_batch=SimpleNamespace(remote=mock.AsyncMock(
            side_effect=AssertionError("Evaluation must not consume training games"),
        )))
        worker.research = SimpleNamespace(emit=mock.Mock())
        metrics = await worker.evaluate_fixed_games(optimizer_step=17)
        self.assertEqual([row["game"] for row in metrics["games"]], self.games[:3])
        self.assertEqual([env.game for env in self.gym.created], self.games[:3])
        self.assertEqual(metrics["optimizer_step"], 17)
        self.assertTrue(metrics["independent_eval"])
        self.assertEqual(metrics["normalized_score_macro"], .5)
        self.assertTrue(all(env.closed and env.seeds == [42] for env in self.gym.created))
        worker.game_scheduler.get_batch.remote.assert_not_called()
        worker.replay_buffer.add_samples.remote.assert_not_called()
        worker.stats_actor.add_textworld_episode.remote.assert_not_called()

    async def test_stop_during_dispatch_does_not_start_new_environments(self):
        entered = asyncio.Event()
        release = asyncio.Event()

        async def claim(size):
            entered.set()
            await release.wait()
            return self.games[:size]

        worker = self.worker(scheduler=SimpleNamespace(
            get_batch=SimpleNamespace(remote=mock.AsyncMock(side_effect=claim)),
        ))
        task = asyncio.create_task(worker.run())
        try:
            await asyncio.wait_for(entered.wait(), timeout=2)
            await worker.stop()
            release.set()
            self.assertEqual(await asyncio.wait_for(task, timeout=2),
                             {"batches": 0, "episodes": 0})
            self.assertEqual(self.gym.created, [])
        finally:
            release.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def test_training_ppo_requires_scheduler(self):
        worker = self.worker()
        with self.assertRaisesRegex(RuntimeError, "shared game scheduler"):
            await worker.run()
        self.assertEqual(self.gym.created, [])

    async def test_failed_rollout_closes_all_created_environments(self):
        worker = self.worker()

        async def failed_step(states):
            raise RuntimeError("inference failed")

        worker._run_textworld_step_batch = failed_step
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            await worker._run_textworld_batch(self.games[:8])
        self.assertEqual(len(self.gym.created), 8)
        self.assertTrue(all(env.closed for env in self.gym.created))
        worker.replay_buffer.add_samples.remote.assert_not_called()
        worker.stats_actor.add_textworld_episode.remote.assert_not_called()


if __name__ == "__main__":
    unittest.main()
