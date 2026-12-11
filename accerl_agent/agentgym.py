"""Bind AgentGym episodes to the AcceRL cg 2bda17c training engine."""

import asyncio
import json
import logging
import math
import os
import re
import time
from pathlib import Path

from accerl_agent import agent_textworld as cg

EPISODE_METRIC_PREFIX = {
    'babyai': 'BabyAI',
    'sciworld': 'SciWorld',
    'searchqa': 'SearchQA',
    'textcraft': 'TextCraft',
    'webarena': 'WebArena',
}


def load_task_ids(path, task):
    # cg framework_benchmark/prepare.py: freeze identical tasks across methods.
    task_names = {task, 'nq', 'hotpotqa'} if task == 'searchqa' else {task}
    ids = []
    for row in json.loads(Path(path).read_text(encoding='utf-8')):
        item_id = row.get('item_id')
        if not isinstance(item_id, str):
            raise ValueError(f'Invalid {task} item_id {item_id!r}')
        prefix, _, index = item_id.rpartition('_')
        if prefix not in task_names or re.fullmatch(r'[0-9]+', index) is None:
            raise ValueError(f'Invalid {task} item_id {item_id!r}')
        ids.append(int(index))
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f'The {task} dataset must contain unique task IDs')
    return ids


def _environment_client(task, env_url):
    from agentenv import envs

    clients = {
        'babyai': envs.BabyAIEnvClient,
        'sciworld': envs.SciworldEnvClient,
        'searchqa': envs.SearchQAEnvClient,
        'textcraft': envs.TextCraftEnvClient,
        'webarena': envs.WebarenaEnvClient,
    }
    return clients[task](env_server_base=env_url, data_len=1)


def _initial_tokens(tokenizer, client, observation):
    # Use AgentGym's task instructions and first observation.
    return list(tokenizer.apply_chat_template([
        {'role': 'system', 'content': 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.'},
        {'role': 'user', 'content': client.conversation_start[0]['value']},
        {'role': 'assistant', 'content': client.conversation_start[1]['value']},
        {'role': 'user', 'content': observation},
    ], add_generation_prompt=True, tokenize=True, return_dict=False))


def _observation_tokens(tokenizer, generated_ids, observation):
    # cg agent_textworld.py: append observations to the original sampled transcript.
    # AgentGym responses can be multi-line. The launcher uses Qwen turn boundaries.
    end_token = '<|im_end|>'
    separator = '' if generated_ids[-1] == tokenizer.convert_tokens_to_ids(end_token) else end_token
    suffix = separator + '\n<|im_start|>user\n' + observation + end_token + '\n<|im_start|>assistant\n'
    return tokenizer.encode(suffix, add_special_tokens=False)


def agentgym_games(args):
    # cg ShuffledGameQueue uses strings as stable keys. Reuse its dispatch order.
    return [str(task_id) for task_id in args.agentgym_task_ids]


class AgentGymRolloutWorker(cg.TextWorldRolloutWorkerActor):
    def __init__(self, args, infer_actor, worker_id, replay_buffer, stats_actor, game_scheduler=None):
        self.args = args
        self.infer_actor = infer_actor
        self.worker_id = worker_id
        self.replay_buffer = replay_buffer
        self.stats_actor = stats_actor
        self.game_scheduler = game_scheduler
        # ScienceWorld env IDs are process-local. Keep all calls from a slot on its owner.
        urls = args.agentgym_env_url.split()
        self.env_url = urls[worker_id % len(urls)]
        self.game_files = agentgym_games(args)
        self.tokenizer = cg.build_tokenizer(args, log=False)
        self.research = None
        self.inference_wait_started_at = None
        self.stopped = False
        self.begin_diagnostics_interval()

    async def _generate_turn(self, prompt_ids, budget):
        if self.stopped:
            return cg.InferenceResult([], [], [], 'abort')
        with self.track_inference_wait():
            return await self.infer_actor.request_generation.remote(prompt_ids, budget)

    async def _collect_episode(self, task_id):
        task = self.args.agentgym_task
        tokenizer = self.tokenizer
        client = await asyncio.to_thread(_environment_client, task, self.env_url)
        try:
            await asyncio.to_thread(client.reset, task_id)
            initial_observation = await asyncio.to_thread(client.observe)
            tokens = _initial_tokens(tokenizer, client, initial_observation)
            records = []
            score = 0.0
            reason = 'step_limit'
            for round_index in range(self.args.tw_max_episode_steps):
                # cg TextWorldRolloutWorkerActor._run_textworld_step_batch: cap this
                # request before sampling or executing its action, never truncate a scored trajectory.
                available = self.args.tw_history_token_window - len(tokens)
                if available <= 0:
                    reason = 'history_limit'
                    break
                prompt_ids = list(tokens)
                budget = min(self.args.infer_max_tokens, available)
                result = await self._generate_turn(prompt_ids, budget)
                ids = result.output_tokens
                logprobs = result.output_logprobs
                if result.stop_reason == 'abort' or not ids:
                    # A failed generation leaves the episode unfinished.
                    return None
                if len(ids) > budget or len(ids) != len(logprobs) or not all(map(math.isfinite, logprobs)):
                    raise ValueError('Sampler returned misaligned token IDs or behavior log-probabilities')
                tokens.extend(ids)

                reply = tokenizer.decode(ids, skip_special_tokens=True)
                executed = True
                if task == 'textcraft':
                    # TextCraftEnvClient.step uses this Action format. As in cg,
                    # penalize malformed actions without advancing the environment.
                    actions = re.findall(r'Action:\s*(.*?)(?=\n|$)', reply, re.DOTALL)
                    executed = len(actions) == 1 and bool(re.search(r'[A-Za-z0-9]', actions[0]))
                if executed:
                    step = await asyncio.to_thread(client.step, reply)
                    observation = step.state
                    next_score = float(step.reward)
                    if not math.isfinite(next_score):
                        raise ValueError(f'Non-finite {task} score: {next_score}')
                    if task == 'sciworld':
                        next_score /= 100.0
                    reward = 0.0
                    if task == 'textcraft':
                        if next_score not in (0.0, 1.0):
                            raise ValueError(f'Expected a binary TextCraft score, got {next_score}')
                        reward = self._compute_step_reward(
                            score, next_score, won=step.done and next_score == 1.0,
                            lost=step.done and next_score == 0.0,
                        )
                    score = next_score
                    if step.done:
                        reason = 'won' if score >= 1.0 else 'lost'
                else:
                    observation = 'Provide exactly one command on the line following Action:.'
                    reward = -self.args.tw_invalid_action_penalty
                records.append(cg.TextWorldStepRecord(
                    training_result=result, prompt_ids=prompt_ids, reward=reward, executed_in_env=executed,
                ))
                if reason in ('won', 'lost') or round_index + 1 == self.args.tw_max_episode_steps:
                    break

                next_tokens = _observation_tokens(tokenizer, ids, observation)
                if len(tokens) + len(next_tokens) >= self.args.tw_history_token_window:
                    reason = 'history_limit'
                    break
                tokens.extend(next_tokens)

            if records:
                # The original AgentGym task scripts place the last score on the
                # final response token. TextCraft uses the cg action rewards above.
                if task != 'textcraft':
                    records[-1].reward = score
                return cg.TextWorldTrajectoryState(
                    env=None, obs='', infos={'max_score': 1}, latest_score=score,
                    transcript_ids=tokens, step_records=records, done=True,
                    won=reason == 'won', lost=reason == 'lost', termination_reason=reason,
                    environment_steps=sum(record.executed_in_env for record in records),
                    invalid_actions=sum(not record.executed_in_env for record in records),
                )
            return None
        finally:
            try:
                await asyncio.to_thread(client.close)
            except Exception:
                logging.getLogger(__name__).warning('Could not release %s task %s', task, task_id, exc_info=True)

    async def _run_textworld_batch(self, game_files):
        results = await asyncio.gather(
            *(self._collect_episode(int(task_id)) for task_id in game_files),
            return_exceptions=True,
        )
        states = []
        for state in results:
            if isinstance(state, BaseException):
                raise state
            if state is not None:
                states.append(state)

        samples = [sample for state in states
                   if (sample := self._build_textworld_episode_rl_sample(state)) is not None]
        if samples:
            await self.replay_buffer.add_samples.remote(samples)

        # cg StatsActor: include completed and budget-limited episodes, with max_score=1.
        reports = []
        for state in states:
            self.interval_episode_count += 1
            self.interval_history_limit_count += state.termination_reason == 'history_limit'
            self.interval_environment_steps_sum += state.environment_steps
            reports.append(self.stats_actor.add_textworld_episode.remote(
                self.worker_id, state.latest_score, 1.0, state.won,
                len(state.step_records), state.invalid_actions,
                episode_reward=sum(record.reward for record in state.step_records),
            ))
        await asyncio.gather(*reports)


class AgentGymSummaryWriter(cg.SummaryWriter):
    def add_scalar(self, tag, scalar_value, global_step=None, *args, **kwargs):
        # cg train_textworld_ppo_gipo_varlenPack.sh uses one attempted window
        # per segment. The upstream driver owns step, flush and close.
        add_scalar = super().add_scalar
        if tag == 'TextWorld/NormalizedScore':
            elapsed_hours = (time.monotonic() - float(os.environ['AGENTGYM_CLOCK_START'])) / 3600
            add_scalar('benchmark/normalized_score_pct', 100 * scalar_value, global_step)
            add_scalar('benchmark/elapsed_hours', elapsed_hours, global_step)
        if tag.startswith('TextWorld/'):
            prefix = EPISODE_METRIC_PREFIX[os.environ['AGENTGYM_TASK']]
            tag = tag.replace('TextWorld/', f'{prefix}/', 1)
        return add_scalar(tag, scalar_value, global_step, *args, **kwargs)


def main():
    args = cg.parse_args()
    if args.pbrs_reward or args.research_config or args.tw_game_manifest:
        raise ValueError('Use TRAIN_FILE for AgentGym tasks. TextWorld PBRS, manifests and research inputs require TextWorld.')
    if (args.rl_algorithm, args.ppo_gae_mode, args.ppo_advantage_normalization, args.clip_mode) != (
        'ppo', 'jit', 'ema_zscore', 'gipo',
    ):
        raise ValueError('The AgentGym recipe uses PPO with GIPO, JIT GAE and EMA Z-score')
    if args.tw_game_limit is not None:
        raise ValueError('Use TRAIN_FILE to select the AgentGym task set')
    args.agentgym_task = os.environ['AGENTGYM_TASK']
    args.agentgym_train_file = str(Path(os.environ['TRAIN_FILE']).resolve())
    args.agentgym_task_ids = load_task_ids(args.agentgym_train_file, args.agentgym_task)
    args.agentgym_env_url = os.environ['AGENTGYM_ENV_URL']
    if not args.agentgym_env_url.strip():
        raise ValueError('AGENTGYM_ENV_URL requires at least one environment server URL')
    args.reference_commit = '2bda17c415766b4ea4fe3809932f643d061ce50a'
    args.launch_module = 'accerl_main'
    # AgentGym clients parse multiline actions. The TextWorld default stops at a newline.
    args.infer_stop_sequences = []
    games = agentgym_games(args)
    cg.validate_args(args, game_files=games)
    print(f"[accerl_main] engine={cg.__file__} rollout={args.rollout_scheduling}", flush=True)
    asyncio.run(cg.run_textworld_train(
        args, game_files=games, rollout_worker_class=AgentGymRolloutWorker,
        writer_class=AgentGymSummaryWriter,
    ))
