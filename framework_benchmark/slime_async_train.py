"""Slime's one-rollout lookahead for the TextWorld PPO benchmark."""

from time import perf_counter

import ray
from slime.ray.placement_group import create_placement_groups, create_rollout_manager, create_training_models
from slime.utils.arguments import parse_args
from slime.utils.full_ppo_checkpoint import commit_full_ppo_checkpoint, handle_checkpoint_signals
from slime.utils.logging_utils import configure_logger, finish_tracking, init_tracking, log
from slime.utils.metric_utils import compute_rollout_step
from slime.utils.misc import should_run_periodic_action
from slime.utils.tensorboard_utils import _TensorboardAdapter


def _validate_args(args):
    if args.advantage_estimator != 'ppo' or args.train_backend != 'megatron' or not args.offload_train:
        raise ValueError('Async TextWorld requires Megatron PPO with separate, offloaded Actor and Critic.')
    if args.colocate or args.offload_rollout or args.release_train or args.rollout_external:
        raise ValueError('Async TextWorld requires a dedicated, resident SGLang rollout engine.')
    if args.debug_train_only or args.debug_rollout_only or args.partial_rollout:
        raise ValueError('Async TextWorld requires training with complete local rollouts.')
    train_gpus = args.actor_num_gpus_per_node
    rollout_gpus = args.rollout_num_gpus or 0
    if args.actor_num_nodes != 1 or min(train_gpus, rollout_gpus) < 1 or train_gpus + rollout_gpus != 4:
        raise ValueError('Async TextWorld uses four local GPUs split between training and rollout.')
    if not args.use_rollout_logprobs:
        raise ValueError('Async PPO requires --use-rollout-logprobs for the behavior-policy ratio.')
    if args.update_weights_interval < 1:
        raise ValueError('--update-weights-interval must be positive.')


def _save(args, rollout_id, rollout_manager, actor_model, critic_model, actor_trains):
    full_ppo = args.save_full_ppo_checkpoint
    force_sync = full_ppo or rollout_id == args.num_rollout - 1
    if actor_trains or full_ppo:
        actor_model.save_model(rollout_id, force_sync=force_sync)
    critic_model.save_model(rollout_id, force_sync=force_sync)
    if args.rollout_global_dataset:
        ray.get(rollout_manager.save.remote(rollout_id))
    if full_ppo:
        commit_full_ppo_checkpoint(args, rollout_id)


def _run_rollouts(args, rollout_manager, actor_model, critic_model, rollouts_per_epoch):
    def stopping():
        return getattr(args, '_full_ppo_stop_requested', False)

    eval_before_training = args.start_rollout_id == 0 and not args.skip_eval_before_train
    if args.eval_interval is not None and (args.num_rollout == 0 or eval_before_training) and not stopping():
        ray.get(rollout_manager.eval.remote(0))
    if stopping() or args.start_rollout_id >= args.num_rollout:
        return

    published_through = learned_through = args.start_rollout_id - 1
    behavior_through = published_through
    pending = rollout_manager.generate.remote(args.start_rollout_id)

    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        start = perf_counter()
        rollout = ray.get(pending)
        rollout_wait = perf_counter() - start
        policy_lag = learned_through - behavior_through
        learner_before = learned_through

        has_next = rollout_id + 1 < args.num_rollout
        save_due = should_run_periodic_action(
            rollout_id, args.save_interval, rollouts_per_epoch, args.num_rollout
        ) or (args.save_full_ppo_checkpoint and not has_next)
        eval_due = should_run_periodic_action(rollout_id, args.eval_interval, rollouts_per_epoch)

        next_behavior_through = published_through
        pending = None
        # Slime's manager saves its current dataset cursor. Keep it at this
        # rollout on checkpoint steps and drain one pending batch on SIGTERM.
        if has_next and not (save_due or eval_due or stopping()):
            pending = rollout_manager.generate.remote(rollout_id + 1)

        start = perf_counter()
        actor_trains = rollout_id >= args.num_critic_only_steps
        value_refs = critic_model.async_train(rollout_id, rollout)
        if actor_trains:
            # Slime passes a per-rank dependency that resolves after the
            # corresponding Critic worker has offloaded from the shared GPU.
            ray.get(actor_model.async_train(rollout_id, rollout, external_data=value_refs))
            learned_through = rollout_id
        else:
            ray.get(value_refs)
        learner_time = perf_counter() - start

        if save_due:
            _save(args, rollout_id, rollout_manager, actor_model, critic_model, actor_trains)

        sync_wait = sync_time = 0.0
        sync_due = has_next and (save_due or (rollout_id + 1) % args.update_weights_interval == 0)
        if not stopping() and (sync_due or eval_due) and learned_through > published_through:
            # All actions in the prefetched batch must use the same weights.
            if pending is not None:
                start = perf_counter()
                ray.wait([pending], fetch_local=False)
                sync_wait = perf_counter() - start
            start = perf_counter()
            actor_model.update_weights()
            sync_time = perf_counter() - start
            published_through = learned_through

        if eval_due and not stopping():
            ray.get(rollout_manager.eval.remote(rollout_id))

        log(args, {
            'rollout/step': compute_rollout_step(args, rollout_id),
            'async/rollout_wait_s': rollout_wait,
            'async/learner_s': learner_time,
            'async/weight_sync_wait_s': sync_wait,
            'async/weight_sync_s': sync_time,
            'async/behavior_policy_rollout': behavior_through,
            'async/learner_policy_rollout': learner_before,
            'async/policy_lag_rollouts': policy_lag,
        }, step_key='rollout/step')

        if pending is None:
            if stopping():
                if not save_due:
                    _save(args, rollout_id, rollout_manager, actor_model, critic_model, actor_trains)
                break
            if has_next:
                pending = rollout_manager.generate.remote(rollout_id + 1)
                next_behavior_through = published_through
        behavior_through = next_behavior_through


@handle_checkpoint_signals
def train(args):
    _validate_args(args)
    configure_logger()
    placement_groups = create_placement_groups(args)
    init_tracking(args)
    try:
        rollout_manager, rollouts_per_epoch = create_rollout_manager(args, placement_groups['rollout'])
        actor_model, critic_model = create_training_models(args, placement_groups, rollout_manager)
        actor_model.update_weights()
        if args.check_weight_update_equal:
            ray.get(rollout_manager.check_weights.remote(action='compare'))
        _run_rollouts(args, rollout_manager, actor_model, critic_model, rollouts_per_epoch)
        if args.use_tensorboard and args.start_rollout_id < args.num_rollout:
            _TensorboardAdapter(args).finish()
        ray.get(rollout_manager.dispose.remote())
    finally:
        finish_tracking(args)


def main():
    train(parse_args())
