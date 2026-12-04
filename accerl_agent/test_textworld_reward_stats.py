import unittest

from accerl_agent.textworld_reward_stats import ActionRewardStats, summarize_action_rewards


class ActionRewardStatsTests(unittest.TestCase):
    def test_uses_action_counts_and_gaps_within_episodes(self):
        summaries = (
            ActionRewardStats.from_rewards(rewards)
            for rewards in ([0, 1, 0, -1, 3, 0], [-1, 0, 2], [0, 0], [])
        )

        self.assertEqual(
            summarize_action_rewards(summaries),
            {
                "nonzero_reward_ratio": 5 / 11,
                "positive_reward_ratio": 3 / 11,
                "zero_reward_episode_ratio": 0.5,
                "first_positive_reward_step": 2.5,
                "reward_gap_mean": 2 / 3,
                "episode_length": 2.75,
            },
        )

    def test_negative_rewards_count_and_adjacent_gap_is_zero(self):
        summary = summarize_action_rewards([ActionRewardStats.from_rewards([-1e-15, -1])])

        self.assertEqual(
            summary,
            {
                "nonzero_reward_ratio": 1.0,
                "positive_reward_ratio": 0.0,
                "zero_reward_episode_ratio": 0.0,
                "reward_gap_mean": 0.0,
                "episode_length": 2.0,
            },
        )

    def test_omits_undefined_metrics(self):
        self.assertEqual(summarize_action_rewards([]), {})
        self.assertEqual(
            summarize_action_rewards([ActionRewardStats.from_rewards([])]),
            {"zero_reward_episode_ratio": 1.0, "episode_length": 0.0},
        )
        self.assertEqual(
            summarize_action_rewards([ActionRewardStats.from_rewards([0.0, -0.0])]),
            {
                "nonzero_reward_ratio": 0.0,
                "positive_reward_ratio": 0.0,
                "zero_reward_episode_ratio": 1.0,
                "episode_length": 2.0,
            },
        )
        self.assertEqual(
            summarize_action_rewards([ActionRewardStats.from_rewards(iter([0.0, 1e-15]))]),
            {
                "nonzero_reward_ratio": 0.5,
                "positive_reward_ratio": 0.5,
                "zero_reward_episode_ratio": 0.0,
                "first_positive_reward_step": 2.0,
                "episode_length": 2.0,
            },
        )
