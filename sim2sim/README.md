# 在原生 MuJoCo 中验证 Microduck 轮滑策略

[独立仿真包](microduck/README.md)包含轮滑模型、网格、平地场景和 HD1910 BAM m6
控制代码。物理仿真与 ONNX 推理均在 CPU 上运行。仓库不含预训练权重，请通过
`--policy` 指定[轮滑训练](../docs/microduck_amp_roller.md)导出的 ONNX。

## 从仓库根目录试跑

普通葫芦步策略从站姿开始。下例按文件修改时间选择最近导出的模型。

```bash
experiment=microduck_amp_roller
policy=$(ls -t "$PWD"/logs/rsl_rl/"$experiment"/*/*.onnx | head -n 1)
(
  cd sim2sim/microduck
  uv run python sim2sim_microduck.py --policy "$policy" --metadata
  uv run python sim2sim_microduck.py --policy "$policy" --headless \
    --start standing --vx 0.25 --duration 8 --csv results/skating.csv
)
```

## 验证轮滑起身

完成[轮滑起身训练](../docs/microduck_amp_roller.md#roller-recovery)后，
使用起身任务导出的模型测试倒地恢复。

```bash
experiment=microduck_amp_roller_recovery
policy=$(ls -t "$PWD"/logs/rsl_rl/"$experiment"/*/*.onnx | head -n 1)
(
  cd sim2sim/microduck
  uv run python sim2sim_microduck.py --policy "$policy" --headless \
    --start prone --vx 0.25 --duration 8 --csv results/recovery.csv
)
```

CSV 的 `vx_requested` 表示请求的前进速度，`vx_policy` 表示实际传给策略的速度。
恢复期间 `recovering` 为真，速度指令归零，站稳后重新发送请求值。

策略输入为 `obs[1,51]`，输出为 `actions[1,14]`。还需核对关节顺序、动作缩放、
默认姿态、舵机参数和恢复判据。修改训练侧资产或控制参数后，需同步独立包的对应文件。
Tracking 导出的模型还有 `time_step` 输入，使用不同的控制流程。
