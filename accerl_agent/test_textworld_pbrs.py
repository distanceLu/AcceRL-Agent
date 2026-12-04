import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

import textworld
import textworld.gym
from textworld.logic import Proposition, Variable

from accerl_agent import agent_textworld as agent
from accerl_agent.textworld_pbrs import TextWorldPotential, token_pbrs_reward


GAMMA_ENV = 0.9
RECIPE = [["carrot", "raw", "sliced"], ["red potato", "roasted", "uncut"]]
INVENTORY = Variable("I", "I")
CARROT = Variable("carrot", "f")
POTATO = Variable("red potato", "f")
MEAL = Variable("meal", "meal")


def recipe_infos(*facts):
    return {"extra.ingredients": RECIPE, "facts": facts}


def inference_result(tokens, stop_reason="stop"):
    return agent.InferenceResult(
        output_tokens=tokens,
        output_logprobs=[-0.5] * len(tokens),
        output_versions=[1] * len(tokens),
        stop_reason=stop_reason,
    )


def worker(*, enabled, scale=1.0):
    result = agent.TextWorldRolloutWorkerActor.__new__(agent.TextWorldRolloutWorkerActor)
    result.args = SimpleNamespace(
        rl_algorithm="ppo",
        pbrs_reward=enabled,
        pbrs_reward_scale=scale,
        gae_gamma=GAMMA_ENV,
        tw_history_token_window=128,
        tw_max_episode_steps=40,
        tw_win_bonus=1.0,
        tw_lost_penalty=0.5,
        tw_invalid_action_penalty=0.1,
    )
    return result


def rollout_state(reason):
    state = agent.TextWorldTrajectoryState(
        env=None, obs="", infos={}, latest_score=3.0, termination_reason=reason,
    )
    transcript = [101]
    for tokens, stop_reason, reward, before, after in (
        ([201, 202], "stop", 1.0, 0.2, 0.4),
        ([301, 302], "abort", 0.0, 0.4, 0.4),
        ([401, 402, 403], "stop", 2.0, 0.4, 0.7),
        ([], "stop", 0.0, 0.7, 0.7),
        ([501], "abort", 0.0, 0.7, 0.7),
    ):
        state.step_records.append(agent.TextWorldStepRecord(
            training_result=inference_result(tokens, stop_reason),
            prompt_ids=list(transcript),
            reward=reward,
            potential_before=before,
            potential_after=after,
        ))
        transcript.extend(tokens)
        transcript.append(102)
    state.transcript_ids = transcript
    return state


class PotentialTests(unittest.TestCase):
    def test_recipe_progress_is_latched_and_matches_actual_ingredients(self):
        recipe_carrot = Variable("ingredient_0", "ingredient")
        recipe_potato = Variable("ingredient_1", "ingredient")
        recipe_facts = (
            Proposition("sliced", [recipe_carrot]),
            Proposition("sliced", [Variable("carrot", "ingredient")]),
            Proposition("roasted", [recipe_potato]),
            Proposition("fried", [POTATO]),
        )
        carrot_in_inventory = Proposition("in", [CARROT, INVENTORY])
        potato_in_inventory = Proposition("in", [POTATO, INVENTORY])
        carrot_sliced = Proposition("sliced", [CARROT])
        potato_roasted = Proposition("roasted", [POTATO])
        meal_in_inventory = Proposition("in", [MEAL, INVENTORY])
        potential = TextWorldPotential.from_infos(recipe_infos(*recipe_facts))
        self.assertEqual(potential.value, 0.0)

        stages = (
            ((carrot_in_inventory,), 0.1),
            ((carrot_in_inventory, potato_in_inventory, carrot_sliced), 0.4),
            ((potato_in_inventory, carrot_sliced, potato_roasted), 0.6),
            ((potato_in_inventory, carrot_sliced, potato_roasted), 0.6),
            ((meal_in_inventory,), 0.9),
        )
        for facts, expected in stages:
            with self.subTest(expected=expected):
                self.assertAlmostEqual(potential.update(recipe_infos(*facts)), expected)
                self.assertAlmostEqual(potential.value, expected)

        reset_with_carrot = TextWorldPotential.from_infos(recipe_infos(carrot_in_inventory))
        self.assertAlmostEqual(reset_with_carrot.value, 0.1)
        self.assertIsNone(TextWorldPotential.from_infos({"facts": []}))

    def test_real_ftwp_game_exposes_progress_and_base_score(self):
        game = (
            Path(__file__).resolve().parents[2]
            / "AcceRL/accerl_vllm/data/tw_games/ftwp/games/train"
            / "tw-cooking-recipe2+take2+cook+cut-ZRg8ClL6Ibdvf9rd.z8"
        )
        if not game.is_file():
            self.skipTest("Local FTWP fixture is unavailable")
        metadata = json.loads(game.with_suffix(".json").read_text())["metadata"]
        env_infos = textworld.EnvInfos(facts=True, won=True, extras=["ingredients"])
        env_id = textworld.gym.register_game(str(game), request_infos=env_infos)
        env = textworld.gym.make(env_id)
        self.addCleanup(env.close)
        _, infos = env.reset()
        potential = TextWorldPotential.from_infos(infos)
        self.assertEqual(potential.value, 0.0)

        checkpoints = {
            "take pork chop from fridge": (1, 0.1),
            "take purple potato from counter": (2, 0.2),
            "cook pork chop with stove": (3, 0.4),
            "cook purple potato with stove": (4, 0.6),
            "slice purple potato with knife": (5, 0.8),
            "prepare meal": (6, 1.1),
        }
        for command in metadata["walkthrough"]:
            _, score, done, infos = env.step(command)
            progress = potential.update(infos)
            if command in checkpoints:
                expected_score, expected_progress = checkpoints[command]
                self.assertEqual(score, expected_score)
                self.assertAlmostEqual(progress, expected_progress)
        self.assertTrue(done and infos["won"])
        self.assertEqual(score, 7)

    def test_last_token_shaping_is_independent_of_action_length(self):
        for length in (1, 2, 8, 16):
            with self.subTest(length=length):
                last_token = token_pbrs_reward(0.4, 0.6, gamma_env=GAMMA_ENV, num_tokens=length)
                self.assertAlmostEqual(
                    last_token,
                    GAMMA_ENV * 0.6 - 0.4,
                )


class RolloutShapingTests(unittest.TestCase):
    def test_reward_shaping_is_opt_in(self):
        cli = [
            "test", "--model-path", "/tmp/model", "--tw-game-dir", "/tmp/games",
            "--train-token-budget", "8192",
        ]
        with mock.patch("sys.argv", cli):
            self.assertFalse(agent.parse_args().pbrs_reward)
        with mock.patch("sys.argv", cli + ["--pbrs-reward", "--pbrs-reward-scale", "0.5"]):
            args = agent.parse_args()
            self.assertTrue(args.pbrs_reward)
            self.assertEqual(args.pbrs_reward_scale, 0.5)

        sample = worker(enabled=False)._build_textworld_episode_rl_sample(rollout_state("won"))
        self.assertEqual(sample.response_rewards, (0.0, 1.0, 0.0, 0.0, 2.0))

    def test_enabled_worker_keeps_base_rewards_for_non_cooking_game(self):
        state = rollout_state("won")
        for record in state.step_records:
            record.potential_before = None
            record.potential_after = None
        sample = worker(enabled=True)._build_textworld_episode_rl_sample(state)
        self.assertEqual(sample.response_rewards, (0.0, 1.0, 0.0, 0.0, 2.0))

    def test_worker_records_progress_and_keeps_invalid_actions_as_self_loops(self):
        rollout = worker(enabled=True)
        rollout.tokenizer = SimpleNamespace(
            decode=mock.Mock(side_effect=["take carrot", "unrecognized command"]),
        )
        rollout._append_transcript_user_content = mock.Mock()
        original_infos = {**recipe_infos(), "admissible_commands": ["take carrot"]}
        successor_infos = {
            **recipe_infos(Proposition("in", [CARROT, INVENTORY])),
            "admissible_commands": ["look"],
        }
        env = SimpleNamespace(step=mock.Mock(return_value=("Carrot taken", 4.0, False, successor_infos)))
        state = agent.TextWorldTrajectoryState(
            env=env, obs="", infos=original_infos, latest_score=3.0, transcript_ids=[101],
            potential=TextWorldPotential.from_infos(original_infos),
        )

        with mock.patch.dict("os.environ", {"TW_EVENT_DIR": ""}):
            for tokens in ([201, 202], [301]):
                pending = agent.TextWorldPendingRequest(
                    state=state, prompt_obs=state.obs, prompt_infos=dict(state.infos),
                    input_ids=list(state.transcript_ids), score_before=state.latest_score,
                )
                rollout._apply_textworld_action_result(pending, inference_result(tokens))

        env.step.assert_called_once_with("take carrot")
        accepted, invalid = state.step_records
        self.assertEqual(accepted.reward, 1.0)
        self.assertEqual(accepted.potential_before, 0.0)
        self.assertAlmostEqual(accepted.potential_after, 0.1)
        self.assertEqual(invalid.reward, -0.1)
        self.assertAlmostEqual(invalid.potential_before, 0.1)
        self.assertAlmostEqual(invalid.potential_after, 0.1)

    def test_terminal_potential_is_zero_on_final_trainable_token(self):
        scale = 0.5
        for reason in ("won", "lost", "step_limit", "history_limit"):
            with self.subTest(reason=reason):
                state = rollout_state(reason)
                baseline = worker(enabled=False)._build_textworld_episode_rl_sample(state)
                shaped = worker(enabled=True, scale=scale)._build_textworld_episode_rl_sample(state)
                self.assertEqual(shaped.boundary_kind, "terminated")
                self.assertEqual(shaped.response_spans, ((1, 3), (7, 10)))
                self.assertEqual(shaped.response_spans, baseline.response_spans)
                self.assertEqual(shaped.response_logprobs, baseline.response_logprobs)
                self.assertEqual(shaped.input_ids, baseline.input_ids)
                delta = [a - b for a, b in zip(shaped.response_rewards, baseline.response_rewards)]
                self.assertEqual((delta[0], delta[2], delta[3]), (0.0, 0.0, 0.0))
                self.assertAlmostEqual(delta[1], scale * (GAMMA_ENV * 0.4 - 0.2))
                self.assertAlmostEqual(delta[4], -scale * 0.4)
                self.assertAlmostEqual(delta[1] + GAMMA_ENV * delta[4], -scale * 0.2)

    def test_truncation_keeps_successor_potential_for_bootstrap(self):
        state = rollout_state("environment_done_without_terminal_signal")
        baseline = worker(enabled=False)._build_textworld_episode_rl_sample(state)
        shaped = worker(enabled=True)._build_textworld_episode_rl_sample(state)
        self.assertEqual(shaped.boundary_kind, "truncated")
        self.assertEqual(shaped.input_ids, tuple(state.transcript_ids))
        delta = [a - b for a, b in zip(shaped.response_rewards, baseline.response_rewards)]
        self.assertAlmostEqual(delta[-1], GAMMA_ENV * 0.7 - 0.4)
        self.assertAlmostEqual(
            delta[1] + GAMMA_ENV * delta[4],
            GAMMA_ENV ** 2 * 0.7 - 0.2,
        )
