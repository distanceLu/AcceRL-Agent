# Slime 完整 PPO checkpoint

`train_textworld_ppo.sh` 默认开启 `--save-full-ppo-checkpoint`，每100个 rollout
保存一次，正常训练结束时额外保存最后一次。`--save-total-limit 1` 保留最新一套
完整 Actor、Critic 和 rollout 数据源状态。

每个角色保留 Megatron 的原生模型分片、Adam 状态、学习率 scheduler 和 RNG。
Actor 与 Critic 使用独立目录，避免价值输出层覆盖 Actor 的语言模型输出层。

## 保存布局

```text
checkpoints/
  latest_complete.json
  latest_checkpointed_iteration.txt
  iter_0000799/
    complete.json
    latest_checkpointed_iteration.txt
    actor/
      latest_checkpointed_iteration.txt
      iter_0000799/
        common.pt
        .metadata
        metadata.json
        *.distcp
    critic/
      latest_checkpointed_iteration.txt
      iter_0000799/...
    rollout/global_dataset_state_dict_799.pt
```

保存时先等待 Actor、Critic 的全部分片写完（包含异步保存的完成等待），再保存
rollout 状态，校验整套文件，最后原子发布 `latest_complete.json`。
只有这一步成功后才清理旧的完整套件。若某个角色或 rollout 保存失败，上一套
完整断点继续保留；恢复不会选中较新的半成品目录。

`latest_complete.json` 是恢复依据，不能通过手工改 iteration 指针来补全缺失状态。
保存保留数量按整套 checkpoint 计算，不按 Actor、Critic 分别即时清理。

## 重新启动训练

```bash
bash /mnt/data/lcx4/AcceRL-Agent/framework_benchmark/train_textworld_ppo.sh --token-level-filter
```

普通模式下不传 `--token-level-filter`。该选项与 checkpoint 保存方式独立。

## 从最后一套完整断点续训

将 `RESUME_FROM` 设为旧运行的 checkpoint 根目录：

```bash
RESUME_FROM=/absolute/path/to/previous/run/checkpoints \
  bash /mnt/data/lcx4/AcceRL-Agent/framework_benchmark/train_textworld_ppo.sh --token-level-filter
```

也可以在脚本末尾直接传 `--load /absolute/path/to/previous/run/checkpoints`。
两种方式都会自动选择 manifest 指向的完整套件，为两个角色设置各自的恢复目录，
恢复 optimizer、scheduler、RNG，以及对应的 rollout 数据源位置。
例如最新编号为 `799` 时，下一步日志编号为 `800`；无需手工指定起点。

保持与原运行相同的模型、并行配置、batch 和训练目标等参数。若之前启用了
`--token-level-filter`，恢复时也应传入。`--num-rollout` 是累计训练目标：
恢复799后指定2500，执行的编号为800至2499。

默认创建新的运行和日志目录，后续 checkpoint 保存在新运行中。原目录不会
因恢复操作被清理。需要合并日志时，应自行选择新的 TensorBoard 展示方式，
不要覆盖旧的 `console.log`。

完整恢复不允许 `--finetune`、`--no-load-optim`、`--no-load-rng`；完整保存
不允许 `--no-save-optim`、`--no-save-rng`。配置或断点不完整时会在训练前报错。

## 停止训练

向训练 driver 发送 SIGINT（Ctrl+C）或 SIGTERM 后，会先完成当前 rollout 的
训练，再保存完整断点并退出；请等待保存完成。此行为从加载本改动的新进程生效。
异常退出或 SIGKILL 不会补存内存状态，此时从最后成功提交的定期断点恢复。

旧的共用路径 checkpoint 可能仅剩 Critic，无法恢复已经被覆盖的 Actor。
恢复入口会拒绝这类目录。
