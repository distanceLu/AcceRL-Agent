# SkyRL baseline on Endless Terminals

Copy the `baseline/` directory into the root of the prepared Endless workspace. The launcher expects the `SkyRL/` and `endless-terminals/` checkouts, public task sources in `public-tasks/`, the workspace Python environment in `.venv/`, and the frozen benchmark inputs in `data/`. Use SkyRL tag `skyrl_train-v0.4.0`, Endless Terminals revision `cb0ae750acfc83dc8a6e88f003d7fd90e0406014`, and public task revision `obiwan96/endless-terminals@26ecf78458e7f756e4d06780d5fbf3dd78e91815`.

Apply the patch once in the workspace before running the launcher.

```bash
git -C SkyRL apply --check ../baseline/patches/skyrl-sync.patch
git -C SkyRL apply ../baseline/patches/skyrl-sync.patch
```

Use `baseline/bootstrap.sh` to set up Python and Apptainer, `baseline/prepare.py` or `baseline/build-sifs.sh` to build and freeze benchmark inputs, and `baseline/container_smoke.py` to verify the prepared runtime. Set `ENDLESS_UV_BIN` and `ENDLESS_MODEL_PATH` to the local uv binary and Qwen2.5-7B-Instruct snapshot when the defaults do not match your host.

Start training from the workspace root. The train mode uses SkyRL's native latest-checkpoint resume by default. Pass `--checkpoint /absolute/path/to/global_step_N` after the run name to select a specific checkpoint. The launcher accepts `ENDLESS_RAY_TMP_ROOT` to put Ray's session directory on a disk with space.

```bash
ENDLESS_GPU_IDS=0,1,2,3 bash baseline/tmux-train.sh endless-ppo-550
```

The baseline targets 550 rollout steps with a checkpoint every 10 steps and validation every 50 steps. Each rollout step samples 256 episodes. The native patch records PPO old–new K3 and preserves the dataloader cursor in the checkpoint.
