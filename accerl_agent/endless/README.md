# AcceRL-Full on Endless Terminals

The [SkyRL baseline](https://github.com/distanceLu/SkyRL/tree/e2a7891085f8516f4f43639ca2e4f19fabe61300/endless-baseline) provides the native synchronous PPO launcher and patch used to prepare the Endless workspace.

The entrypoint runs one vLLM inference GPU alongside three AcceRL FSDP2 training GPUs. It uses the frozen Qwen2.5-7B-Instruct snapshot, 2,234 training tasks, 192 validation tasks, and their existing SIF images. A local CPU subprocess in the existing SkyRL environment runs the original multi-turn generator, container backend, verifier, and validation code. The AcceRL driver uses the repository's Python 3.10 environment.

## Launch commands

Run the offline smoke, one 256-episode pressure run, and the 2,560-episode pilot in sequence. After the pilot exits, the preflight script starts a new process, restores the full checkpoint, and performs one further update using restored replay.

```bash
ENDLESS_GPU_IDS=0,1,2,3 bash accerl_agent/endless/preflight.sh runs/Endless/full-preflight
```

To test 32 concurrent episodes for two 256-episode windows against the existing pressure run, start from the initial snapshot in a separate directory. Each window drains before the next one is dispatched. This pressure setting changes both episode concurrency and vLLM `max_num_seqs`.

```bash
bash accerl_agent/endless/tmux-train.sh accerl-full-concurrency32 pressure \
  runs/Endless/concurrency-32-2steps --concurrency 32 --pressure-steps 2
```

Start formal training after the preflight passes. To resume, keep the same run directory. Explicit checkpoint paths are also accepted with `--resume /absolute/path/to/episodes-NNNNNN`. Use a fresh run directory when branching from an earlier checkpoint.

```bash
bash accerl_agent/endless/tmux-train.sh accerl-full train runs/Endless/full
bash accerl_agent/endless/tmux-train.sh accerl-full-resume resume runs/Endless/full
bash accerl_agent/endless/launch.sh eval runs/Endless/eval-50 \
  --model runs/Endless/full/exports/episodes-012800/policy
```

The aligned optimizer configuration uses 32-way rollout concurrency, 85 episodes per training rank, an Actor rate of `5e-7`, a Value Head rate of `1e-6`, 20 optimizer updates of linear warmup followed by constant rates, and AdamW weight decay of `0.01`. Start it from the initial model in a separate run directory. Use its saved configuration when resuming.

```bash
bash accerl_agent/endless/tmux-train.sh accerl-full-550-aligned train \
  runs/Endless/full-32-aligned --config accerl_agent/endless/full-aligned.json
```

To lift a saved configuration's sequence cap at a checkpoint, resume with that configuration and `--resume-with-token-only-packing`. The resume check verifies the original configuration and records the change in the run directory. Use the same command for recovery during the first window after the change. Once a token-only checkpoint has been saved, `config-token-only.json` also supports ordinary resume.

The temperature-1.0 HL-Gauss run uses the configuration in `full-hl-gauss-temp1.json`. Set the model and SkyRL workspace paths for your host before launching. Use a fresh run directory for a new experiment.

```bash
ENDLESS_GPU_IDS=0,1,2,3 bash accerl_agent/endless/tmux-train.sh accerl-hl-gauss-temp1 train \
  runs/Endless/full-hl-gauss-temp1 --config accerl_agent/endless/full-hl-gauss-temp1.json \
  --recycle-environment
```

## Budget and metrics

- A prompt receives 16 independent rollouts. Equivalent Rollout Step advances every 256 completed attempts, including recorded environment failures and timeouts. The deterministic prompt order uses the frozen training rows and seed 42. It uses AcceRL's own order generator.
- The trainer uses a global optimizer window of 192 episode uses with the original configuration and 255 with the aligned configuration. Both use three training ranks, variable-length packs with an 18,432-token budget, and a cumulative target of two training uses per admitted episode. The aligned configuration limits each pack by tokens. Replay samples may receive different numbers of updates. TensorBoard and the optimizer records report total and unique episode uses.
- Generation and training overlap. Weight publications use the existing AcceRL vLLM interrupt/resume mechanism. At each 2,560-episode boundary, all outstanding environments and optimizer windows drain before the FSDP state, optimizer, replay buffers, RNGs, policy version, EMA and sample cursor are committed. Checkpoint retention is three. Resume restores state before the first new generation.
- Every 12,800 episodes, including 140,800, the current actor is exported in BF16 and the native SkyRL evaluator scores all 192 validation tasks against those weights. The run preserves all HF exports and validation results. Online validation uses the live vLLM engine at the AcceRL run's sampling temperature. Standalone evaluation uses the original SkyRL engine.
- TensorBoard is under `tensorboard/`. Per-episode summaries are under `sampling/`. Optimizer segments and checkpoint boundaries are under `optimizer/` and `boundaries/`. GPU memory and utilization are in `gpu.csv` and `gpu-sm.log`. The launcher also records DCGM SM Active when the host engine exposes the profiling field.
- The rollout metrics `kv_cache_recompute_seconds`, `kv_cache_recompute_count`, and `kv_cache_recompute_mean_seconds` report vLLM prefill after a weight update interrupts a request that has already generated tokens. Each measurement runs from scheduling to the first resumed token. The total sums request latencies, which can overlap.
- The `episode_tokens` rollout statistics count the prompt, generated output, and environment observations, including the final observation. When configured, `length_penalty_mean` and `length_penalty_fraction` track the cost applied to replay samples, and `training_reward_mean` reports the shaped reward alongside the original environment reward.
- The preflight writes `pilot/resume-verification.json` with the restored optimizer step, next task, replay fingerprints, and first successful optimizer update after process restart. Boundary records include validation time, training time excluding validation, and a pilot-based total training estimate.

To compare completed evaluation points, use the SkyRL baseline directory with the new run.

```bash
/mnt/data/lcx4/miniforge3/envs/accerl-agent/bin/python -m accerl_agent.endless.compare \
  --skyrl-run /mnt/data/lcx4/Endless-Terminals-SkyRL/runs/endless-ppo-550 \
  --full-run runs/Endless/full --output runs/Endless/comparison
```

The comparison uses measured run time including periodic validation, cumulative completed episodes, loss-mask rollout tokens, and non-padding training token uses. Time spent between stopped processes is excluded. The step-zero point is the earlier SkyRL evaluation of the same initial snapshot.
