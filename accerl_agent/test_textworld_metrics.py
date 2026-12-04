"""CPU checks of production metrics without initializing Ray, vLLM, or CUDA."""

import __future__
import argparse
import ast
from collections import deque
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from accerl_agent.textworld_reward_stats import (
    ACTION_REWARD_METRICS_PREFIX, ActionRewardStats, summarize_action_rewards,
)
from framework_benchmark.textworld_logging import summarize


SOURCE = Path(__file__).with_name("agent_textworld.py")


def production_metrics():
    tree = ast.parse(SOURCE.read_text())
    nodes = [node for node in tree.body if (
        isinstance(node, ast.ClassDef) and node.name == "StatsActor"
    ) or (
        isinstance(node, ast.FunctionDef) and node.name == "parse_args"
    )]
    for node in nodes:
        node.decorator_list = []
    module = ast.Module(body=nodes, type_ignores=[])
    namespace = dict(
        argparse=argparse, deque=deque, math=math, os=os, time=time,
        ACTION_REWARD_METRICS_PREFIX=ACTION_REWARD_METRICS_PREFIX,
        ActionRewardStats=ActionRewardStats, summarize_action_rewards=summarize_action_rewards,
    )
    exec(compile(module, str(SOURCE), "exec", flags=__future__.annotations.compiler_flag), namespace)
    return namespace


class TextWorldMetricsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.production = production_metrics()

    def actor(self):
        argv = ["test", "--model-path", "/tmp/model", "--tw-game-dir", "/tmp/games",
                "--train-token-budget", "8192"]
        with patch("sys.argv", argv):
            args = self.production["parse_args"]()
        self.assertEqual(args.metrics_window_size, 192)
        return self.production["StatsActor"](args.metrics_window_size, 600)

    def add(self, actor, score, maximum, won=False, worker_id=0):
        actor.add_textworld_episode(worker_id, score, maximum, won, 1, 0)

    def test_unequal_maxima_match_slime_episode_mean(self):
        actor = self.actor()
        results = [(4, 4, True), (0, 12, False), (1, 2, False)]
        for score, maximum, won in results:
            self.add(actor, score, maximum, won)
        stats = actor.get_stats()
        slime = summarize([SimpleNamespace(metadata={"evaluation_result": dict(
            score=score, max_score=maximum, won=won,
        )}) for score, maximum, won in results])
        self.assertAlmostEqual(stats["tw_normalized_score"], .5)
        self.assertAlmostEqual(stats["tw_normalized_score"], slime["NormalizedScore"])
        self.assertAlmostEqual(stats["tw_win_rate"], slime["WinRate"])

    def test_latest_192_reports_across_workers_and_repeated_reads(self):
        actor = self.actor()
        for _ in range(192):
            self.add(actor, 4, 4, True, worker_id=0)
        self.assertEqual(actor.get_stats()["tw_win_rate"], 1)
        self.add(actor, 0, 12, worker_id=1)
        stats = actor.get_stats()
        self.assertAlmostEqual(stats["tw_win_rate"], 191 / 192)
        self.assertAlmostEqual(stats["tw_normalized_score"], 191 / 192)
        self.assertEqual(stats["active_workers"], 2)
        self.assertEqual(actor.get_stats(), stats)
        for _ in range(191):
            self.add(actor, 0, 12, worker_id=1)
        self.assertEqual(actor.get_stats()["tw_win_rate"], 0)
        self.assertEqual(actor.get_stats()["tw_normalized_score"], 0)

    def test_partial_window_uses_available_episodes(self):
        actor = self.actor()
        self.add(actor, 4, 4, True)
        self.add(actor, 0, 12)
        self.assertEqual(actor.get_stats()["tw_win_rate"], .5)
        self.assertEqual(actor.get_stats()["tw_normalized_score"], .5)

    def test_zero_maximum_is_excluded_from_score_but_counts_for_win_rate(self):
        actor = self.actor()
        self.add(actor, 4, 4, True)
        self.add(actor, 0, 0)
        self.assertEqual(actor.get_stats()["tw_win_rate"], .5)
        self.assertEqual(actor.get_stats()["tw_normalized_score"], 1)

    def test_empty_or_zero_maximum_window_remains_readable(self):
        actor = self.actor()
        self.assertEqual(actor.get_stats()["tw_normalized_score"], 0)
        self.add(actor, 0, 0)
        self.assertEqual(actor.get_stats()["tw_normalized_score"], 0)

    def test_invalid_scores_fail_instead_of_logging_misleading_values(self):
        for score, maximum in [(math.nan, 4), (math.inf, 4), (0, math.inf), (0, -1)]:
            with self.subTest(score=score, maximum=maximum):
                actor = self.actor()
                self.add(actor, score, maximum)
                with self.assertRaisesRegex(ValueError, "Invalid TextWorld score/max_score"):
                    actor.get_stats()

    def test_reward_empty_window_and_legacy_reports_have_no_denominator(self):
        actor = self.actor()
        stats = actor.get_stats()
        self.assertEqual(stats["tw_reward_mean"], 0)
        self.assertEqual(stats["tw_reward_episode_count"], 0)
        self.add(actor, 4, 4, True)
        stats = actor.get_stats()
        self.assertEqual(stats["tw_reward_mean"], 0)
        self.assertEqual(stats["tw_reward_episode_count"], 0)
        self.assertEqual(stats["tw_win_rate"], 1)

    def test_reward_uses_reported_returns_including_negative_zero_and_zero_max(self):
        actor = self.actor()
        for worker_id, score, maximum, won, reward in [
            (0, 4, 4, True, -2.5),
            (1, 0, 0, False, .25),
            (2, 1, 2, False, 0),
        ]:
            actor.add_textworld_episode(
                worker_id, score, maximum, won, 1, 0,
                episode_reward=reward,
            )
        stats = actor.get_stats()
        self.assertAlmostEqual(stats["tw_reward_mean"], -.75)
        self.assertEqual(stats["tw_reward_episode_count"], 3)
        self.assertAlmostEqual(stats["tw_normalized_score"], .75)
        self.assertAlmostEqual(stats["tw_win_rate"], 1 / 3)

    def test_reward_weights_episodes_equally_despite_different_step_counts(self):
        actor = self.actor()
        actor.add_textworld_episode(0, 0, 4, False, 1, 0, episode_reward=-3)
        actor.add_textworld_episode(1, 4, 4, True, 40, 7, episode_reward=1)
        stats = actor.get_stats()
        self.assertEqual(stats["tw_reward_mean"], -1)
        self.assertEqual(stats["tw_reward_episode_count"], 2)

    def test_reward_latest_192_episodes_across_workers_and_repeated_reads(self):
        actor = self.actor()
        for _ in range(192):
            actor.add_textworld_episode(0, 4, 4, True, 1, 0, episode_reward=2)
        self.assertEqual(actor.get_stats()["tw_reward_mean"], 2)
        actor.add_textworld_episode(1, 0, 0, False, 40, 3, episode_reward=-2)
        stats = actor.get_stats()
        self.assertAlmostEqual(stats["tw_reward_mean"], (191 * 2 - 2) / 192)
        self.assertEqual(stats["tw_reward_episode_count"], 192)
        self.assertEqual(stats["active_workers"], 2)
        self.assertEqual(actor.get_stats(), stats)
        for index in range(191):
            actor.add_textworld_episode(
                1 + index % 3, 0, 4, False, 1, 0, episode_reward=-2,
            )
        self.assertEqual(actor.get_stats()["tw_reward_mean"], -2)
        self.assertEqual(actor.get_stats()["tw_reward_episode_count"], 192)

    def test_missing_rewards_do_not_dilute_mean_but_advance_episode_window(self):
        actor = self.actor()
        actor.add_textworld_episode(0, 4, 4, True, 1, 0, episode_reward=5)
        for _ in range(191):
            self.add(actor, 0, 0, worker_id=1)
        stats = actor.get_stats()
        self.assertEqual(stats["tw_reward_mean"], 5)
        self.assertEqual(stats["tw_reward_episode_count"], 1)
        # The next completed legacy report evicts the oldest episode, including
        # its reward. A separate queue of only known rewards would retain it.
        self.add(actor, 0, 4, worker_id=2)
        stats = actor.get_stats()
        self.assertEqual(stats["tw_reward_mean"], 0)
        self.assertEqual(stats["tw_reward_episode_count"], 0)
        actor.add_textworld_episode(3, 0, 0, False, 1, 0, episode_reward=0)
        self.assertEqual(actor.get_stats()["tw_reward_episode_count"], 1)
        self.assertEqual(actor.get_stats()["tw_reward_mean"], 0)

    def test_nonfinite_episode_rewards_fail_instead_of_polluting_mean(self):
        for reward in [math.nan, math.inf, -math.inf]:
            with self.subTest(episode_reward=reward):
                actor = self.actor()
                actor.add_textworld_episode(
                    0, 0, 4, False, 1, 0, episode_reward=reward,
                )
                with self.assertRaisesRegex(ValueError, "Invalid TextWorld episode reward"):
                    actor.get_stats()

    def test_action_reward_metrics_pool_valid_denominators_for_base_and_train(self):
        actor = self.actor()
        episodes = (
            ([0, 1, 0, -1], [0, -0.1, 0, 0]),
            ([0], [0.2]),
            ([], []),
            ([-1, 0, 0, -1, 1], None),
        )
        for base, train in episodes:
            actor.add_textworld_episode(
                0, 0, 4, False, len(base), 0, episode_reward=sum(base),
                base_action_reward_stats=ActionRewardStats.from_rewards(base),
                train_action_reward_stats=(
                    ActionRewardStats.from_rewards(train) if train is not None else None
                ),
            )

        stats = actor.get_stats()
        base_prefix = "TextWorld/ActionReward/base/"
        train_prefix = "TextWorld/ActionReward/train/"
        expected_base = {
            "nonzero_reward_ratio": 0.5,
            "positive_reward_ratio": 0.2,
            "zero_reward_episode_ratio": 0.5,
            "first_positive_reward_step": 3.5,
            "reward_gap_mean": 1.0,
            "episode_length": 2.5,
        }
        expected_train = {
            "nonzero_reward_ratio": 0.4,
            "positive_reward_ratio": 0.2,
            "zero_reward_episode_ratio": 1 / 3,
            "first_positive_reward_step": 1.0,
            "episode_length": 5 / 3,
        }
        for metric, expected in expected_base.items():
            self.assertAlmostEqual(stats[base_prefix + metric], expected)
        for metric, expected in expected_train.items():
            self.assertAlmostEqual(stats[train_prefix + metric], expected)
        self.assertNotIn(train_prefix + "reward_gap_mean", stats)

    def test_missing_action_reward_stats_do_not_dilute_or_outlive_window(self):
        actor = self.production["StatsActor"](2, 600)
        episode = ActionRewardStats.from_rewards([0.0, 1.0])
        actor.add_textworld_episode(0, 1, 4, False, 2, 0, base_action_reward_stats=episode)
        self.add(actor, 0, 4, worker_id=1)

        stats = actor.get_stats()
        self.assertEqual(stats["TextWorld/ActionReward/base/episode_length"], 2.0)
        self.assertEqual(stats["TextWorld/ActionReward/base/first_positive_reward_step"], 2.0)
        self.assertNotIn("TextWorld/ActionReward/train/episode_length", stats)
        self.assertEqual(actor.get_stats(), stats)

        self.add(actor, 0, 4, worker_id=1)
        self.assertFalse(any(key.startswith("TextWorld/ActionReward/") for key in actor.get_stats()))


if __name__ == "__main__":
    unittest.main()
