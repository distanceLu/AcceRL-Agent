from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass


ACTION_REWARD_METRICS_PREFIX = "TextWorld/ActionReward/"


@dataclass(frozen=True)
class ActionRewardStats:
    action_count: int
    nonzero_reward_count: int
    positive_reward_count: int
    first_positive_reward_step: int | None
    reward_gap_sum: int

    @classmethod
    def from_rewards(cls, rewards: Iterable[float]) -> ActionRewardStats:
        action_count = 0
        nonzero_reward_count = 0
        positive_reward_count = 0
        first_positive_reward_step = None
        previous_nonzero_step = None
        reward_gap_sum = 0
        for action_count, reward in enumerate(rewards, start=1):
            if reward == 0.0:
                continue
            nonzero_reward_count += 1
            if previous_nonzero_step is not None:
                reward_gap_sum += action_count - previous_nonzero_step - 1
            previous_nonzero_step = action_count
            if reward > 0.0:
                positive_reward_count += 1
                if first_positive_reward_step is None:
                    first_positive_reward_step = action_count
        return cls(
            action_count=action_count,
            nonzero_reward_count=nonzero_reward_count,
            positive_reward_count=positive_reward_count,
            first_positive_reward_step=first_positive_reward_step,
            reward_gap_sum=reward_gap_sum,
        )


def summarize_action_rewards(episodes: Iterable[ActionRewardStats]) -> dict[str, float]:
    episode_count = 0
    action_count = 0
    nonzero_reward_count = 0
    positive_reward_count = 0
    zero_reward_episode_count = 0
    first_positive_step_sum = 0
    positive_reward_episode_count = 0
    reward_gap_sum = 0
    reward_gap_count = 0
    for episode in episodes:
        episode_count += 1
        action_count += episode.action_count
        nonzero_reward_count += episode.nonzero_reward_count
        positive_reward_count += episode.positive_reward_count
        zero_reward_episode_count += episode.nonzero_reward_count == 0
        if episode.first_positive_reward_step is not None:
            first_positive_step_sum += episode.first_positive_reward_step
            positive_reward_episode_count += 1
        reward_gap_sum += episode.reward_gap_sum
        reward_gap_count += max(0, episode.nonzero_reward_count - 1)

    if episode_count == 0:
        return {}
    summary = {
        "zero_reward_episode_ratio": zero_reward_episode_count / episode_count,
        "episode_length": action_count / episode_count,
    }
    if action_count:
        summary["nonzero_reward_ratio"] = nonzero_reward_count / action_count
        summary["positive_reward_ratio"] = positive_reward_count / action_count
    if positive_reward_episode_count:
        summary["first_positive_reward_step"] = (
            first_positive_step_sum / positive_reward_episode_count
        )
    if reward_gap_count:
        summary["reward_gap_mean"] = reward_gap_sum / reward_gap_count
    return summary
