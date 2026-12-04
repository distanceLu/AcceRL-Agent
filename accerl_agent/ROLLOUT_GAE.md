# Rollout GAE

默认 `--ppo-gae-mode jit` 保留原有实现和优势归一化选项。

在启动命令末尾增加 `--ppo-gae-mode rollout` 即可启用 rollout GAE。

```bash
bash accerl_agent/train_textworld_ppo.sh --ppo-gae-mode rollout
# 使用 GIPO objective 时：
bash accerl_agent/train_textworld_ppo_gipo.sh --ppo-gae-mode rollout
```

该开关会将 `ppo_advantage_normalization` 设为 `optimizer_window`，包括原脚本
已经传入 `ema_zscore` 的情况。最终生效的配置记录在运行参数 JSON 和启动日志中。
原启动脚本的目录名称仍沿用其命名规则；比较实验时以保存的参数为准。

## 数据与更新语义

1. vLLM 在动作生成时，把用于预测 token `p` 的 hidden state `p-1` 同时交给
   LM Head 和同步到推理卡的 FP32 Value Head。Value 复用现有的骨干前向和 prefix
   cache。GPU worker 按批取回标量 value，并按实际返回的 token 对齐。
2. 中断续写保留已有 token、logprob 和 value。同步后生成的 token 使用当时的 critic
   版本，因此同一动作或同一局可以包含多个版本的 value。
3. CPU rollout worker 在一局结束后，用对齐到有效 response token 的 value 和奖励算
   GAE。Replay 保存冻结的 `raw_advantages`、`returns` 和 `value_version`，其中
   `value_version` 记录使用过的最新 critic optimizer step。
4. `won`、`lost`、`step_limit` 和 `history_limit` 仍按终止处理。环境若返回需要
   bootstrap 的截断，且最终 observation 尚未经过模型，该局照常计入 rollout 指标，
   训练样本会跳过 replay 并记录原因。
5. Trainer 按当前 optimizer window 的全 rank 有效 response token，汇总 FP64 的
   `sum(A)`、`sum(A²)` 和 `count`，用总体方差归一化 actor advantage。Critic 使用
   原始冻结 return。每个 pack 做一次带梯度的训练前向和反向。

对比 11 月 4 日的历史实验时，应注明当时用整条轨迹的额外 prefill 和单一快照构造目标。
当前实现按生成时的 value 构造目标，并省去这次 prefill。

## 验证

```bash
/mnt/data/lcx4/miniforge3/envs/accerl-agent/bin/python -m unittest accerl_agent.test_rollout_gae -v

# 可选：使用空闲 GPU，创建临时小模型，不下载模型或安装依赖。
ACCERL_RUN_GPU_TESTS=1 CUDA_VISIBLE_DEVICES=4 \
  /mnt/data/lcx4/miniforge3/envs/accerl-agent/bin/python -m unittest accerl_agent.test_rollout_critic_gpu -v
```

vLLM 适配器针对 `requirement.txt` 中固定的 0.24.0 版本，支持当前 eager generation
路径、chunked prefill 和 TP/DP。它不支持 pipeline parallel、DBO 或 speculative
decoding；这些不是当前训练入口启用的配置。
