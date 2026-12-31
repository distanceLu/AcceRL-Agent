"""Endless worker extensions over the AcceRL training and inference workers."""

from collections import deque
import hashlib
from pathlib import Path
import pickle
import random
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict, StateDictOptions
from torch.distributed.tensor import DTensor

from accerl_agent.agent_textworld import FSDPTrainWorker, OnlineGenerationState, VLLMInferenceActor


class EndlessReplayBuffer:
    def __init__(self, capacity, rank, seed):
        self.samples = deque(maxlen=capacity)
        self.rank = rank
        self.random = random.Random(seed + rank)

    def add_samples(self, samples):
        self.samples.extend(samples)
        return len(self.samples)

    def sample(self, batch_size):
        return self.random.sample(list(self.samples), min(batch_size, len(self.samples)))

    def get_stats(self):
        return dict(size=len(self.samples), capacity=self.samples.maxlen)

    def signature(self):
        return hashlib.sha256(pickle.dumps((tuple(self.samples), self.random.getstate()))).hexdigest()

    def save(self, directory):
        with (Path(directory) / f"replay-{self.rank}.pkl").open("wb") as file:
            pickle.dump((self.samples, self.random.getstate(), self.signature()), file)

    def restore(self, directory):
        with (Path(directory) / f"replay-{self.rank}.pkl").open("rb") as file:
            self.samples, rng, signature = pickle.load(file)
        self.random.setstate(rng)
        if self.signature() != signature:
            raise RuntimeError("Replay, behavior log probabilities, or sampler RNG failed to restore")
        return dict(size=len(self.samples), signature=signature)


class EndlessInferenceActor(VLLMInferenceActor):
    def __init__(self, args, dtype):
        super().__init__(args, dtype)
        self.runner.stop_sequences = None
        self.runner.top_p = None
        self.runner.measure_kv_cache_recompute = True
        self.pause_started = None
        self.paused_seconds = 0.0

    def pause_clock(self):
        return self.paused_seconds + (
            time.monotonic() - self.pause_started if self.pause_started is not None else 0.0
        )

    async def pause_and_wait_idle(self):
        self.pause_started = time.monotonic()
        await super().pause_and_wait_idle()

    async def resume_generation(self, increment_version=False):
        version = await super().resume_generation(increment_version=increment_version)
        self.paused_seconds = self.pause_clock()
        self.pause_started = None
        return version

    def restore_policy_version(self, version):
        self.runner.version = version

    async def generate_turn(self, input_ids, max_tokens, seed):
        if self.stopped:
            raise RuntimeError("Endless inference worker is stopped")
        request_index = self.next_request_index
        self.next_request_index += 1
        state = OnlineGenerationState(
            index=request_index, input_ids=input_ids, requested_max_tokens=max_tokens,
        )
        state.sampling_seed = seed
        pause_before = self.pause_clock()
        started = time.monotonic()
        result = await self._run_generation(state)
        return dict(tokens=result.output_tokens, logprobs=result.output_logprobs,
                    versions=result.output_versions, stop_reason=result.stop_reason,
                    seconds=time.monotonic() - started,
                    sync_wait_seconds=self.pause_clock() - pause_before,
                    kv_cache_recompute_seconds=state.kv_cache_recompute_seconds,
                    kv_cache_recompute_count=state.kv_cache_recompute_count)


class EndlessTrainWorker(FSDPTrainWorker):
    def _sample_fixed_episode_batch(self):
        samples = super()._sample_fixed_episode_batch()
        self.selected_episode_ids = [int(sample.telemetry_id) for sample in samples]
        return samples

    def _run_ppo_optimizer_step(self, *args, **kwargs):
        result = super()._run_ppo_optimizer_step(*args, **kwargs)
        if not result.get("optimizer_step_skipped"):
            self.committed_episodes.extend(self.selected_episode_ids)
            self.committed_input_tokens += int(result["global_pack_token_count"])
            self.committed_loss_tokens += int(result["global_valid_token_count"])
        return result

    def train_until_next_sync(self, *args, **kwargs):
        self.committed_episodes = []
        self.committed_input_tokens = 0
        self.committed_loss_tokens = 0
        result = super().train_until_next_sync(*args, **kwargs)
        gradient_norm = getattr(self, "last_gradient_norm", None)
        if getattr(self.args, "hl_gauss_num_bins", 0):
            critic_norm = self.last_critic_gradient_norm
            if isinstance(critic_norm, DTensor):
                critic_norm = critic_norm.full_tensor()
            if isinstance(gradient_norm, DTensor):
                gradient_norm = gradient_norm.full_tensor()
            result.update(actor_gradient_norm=float(gradient_norm.item()),
                          critic_gradient_norm=float(critic_norm.item()))
        elif isinstance(gradient_norm, DTensor):
            gradient_norm = gradient_norm.to_local()
        value_head_lr = next(
            group["lr"] for group in self.optimizer.param_groups if group["group_name"] == "value_head"
        )
        return dict(
            result, committed_episode_ids=self.committed_episodes,
            committed_input_tokens=self.committed_input_tokens,
            committed_loss_tokens=self.committed_loss_tokens,
            value_head_learning_rate=value_head_lr,
            gradient_norm=float(gradient_norm.item()) if gradient_norm is not None else 0.0,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device),
        )

    def training_model(self):
        return torch.nn.ModuleDict(dict(policy=self.model, value_head=self.value_head))

    @staticmethod
    def tensor_probe(value):
        local = value.to_local() if isinstance(value, DTensor) else value
        flat = local.detach().reshape(-1)
        return flat[::max(1, flat.numel() // 16)].float().cpu().tolist()

    def resume_probe(self):
        policy = self.policy_trainable_parameters[len(self.policy_trainable_parameters) // 2]
        value = self.value_head_parameters[0]
        moment = self.optimizer.state[policy]
        return dict(
            policy=self.tensor_probe(policy), value=self.tensor_probe(value),
            adam_step=self.tensor_probe(moment["step"]),
            adam_avg=self.tensor_probe(moment["exp_avg"]),
            adam_avg_sq=self.tensor_probe(moment["exp_avg_sq"]),
            learning_rates=[group["lr"] for group in self.optimizer.param_groups],
            next_learning_rate=self._get_current_lr(
                self.optimizer_step, self.args.learning_rate, self.args.lr_warmup_steps, self.args.max_steps,
            ),
            optimizer_step=self.optimizer_step, train_window_step=self.train_window_step,
            train_micro_step=self.train_micro_step, ema_mean=self.ppo_adv_ema_mean,
            ema_variance=self.ppo_adv_ema_variance,
        )

    def save_training_state(self, directory):
        directory = Path(directory)
        if not self.optimizer_step or self.pending_prepared_samples:
            raise RuntimeError("Checkpoint requires a prepared, completed optimizer window")
        options = StateDictOptions(cpu_offload=False)
        model_state, optim_state = get_state_dict(self.training_model(), self.optimizer, options=options)
        dcp.save(dict(model=model_state, optimizer=optim_state),
                 checkpoint_id=directory / "distributed", process_group=self.loss_pg)
        probe = self.resume_probe()
        torch.save(dict(
            probe=probe, published_optimizer_steps=self.published_optimizer_steps,
            python_rng=random.getstate(), numpy_rng=np.random.get_state(),
            torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(self.device),
        ), directory / f"worker-{self.rank}.pt")
        return dict(rank=self.rank, optimizer_step=self.optimizer_step)

    def restore_training_state(self, directory):
        directory = Path(directory)
        saved = torch.load(directory / f"worker-{self.rank}.pt", weights_only=False, map_location="cpu")
        model = self.training_model()
        options = StateDictOptions(cpu_offload=False)
        model_state, optim_state = get_state_dict(model, self.optimizer, options=options)
        payload = dict(model=model_state, optimizer=optim_state)
        dcp.load(payload, checkpoint_id=directory / "distributed", process_group=self.loss_pg)
        set_state_dict(
            model, self.optimizer, model_state_dict=payload["model"],
            optim_state_dict=payload["optimizer"], options=options,
        )
        probe = saved["probe"]
        self.optimizer_step = probe["optimizer_step"]
        self.train_window_step = probe["train_window_step"]
        self.train_micro_step = probe["train_micro_step"]
        self.ppo_adv_ema_mean = probe["ema_mean"]
        self.ppo_adv_ema_variance = probe["ema_variance"]
        self.published_optimizer_steps = saved["published_optimizer_steps"]
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"], self.device)
        if self.resume_probe() != probe:
            raise RuntimeError("Model, optimizer, schedule, or EMA failed to restore")
        return dict(rank=self.rank, optimizer_step=self.optimizer_step, ema_restored=True)

    def export_actor(self, directory):
        directory = Path(directory)
        state = {}
        with torch.no_grad():
            for name, param in self.policy_params:
                # Cast before all-gather to bound collective and host memory.
                full = param.detach().to(torch.bfloat16).full_tensor()
                if self.rank == 0:
                    state[name] = full.cpu().contiguous()
                del full
        if self.rank == 0:
            directory.mkdir(parents=True)
            self.model.save_pretrained(directory, state_dict=state, safe_serialization=True)
            self.tokenizer.save_pretrained(directory)
        dist.barrier(group=self.loss_pg)
