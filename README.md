![Frost Rush 圣诞封面，Microduck 脚穿轮滑鞋滑过终点线](docs/picture/frost_rush_christmas_2k.jpg)

# Microduck-RL

Microduck-RL 基于 [mjlab](https://github.com/mujocolab/mjlab)，用 MuJoCo Warp
并行仿真 Microduck，用 RSL-RL 训练策略。仓库包含步行和轮滑两套模型、
50 Hz 参考动作和用于验证轮滑策略的独立 CPU 仿真程序。

| 想做什么 | 从这里开始 |
| --- | --- |
| 用速度指令控制行走、横移、转向和起身 | [AMP 步行](docs/microduck_amp.md) |
| 训练葫芦步和轮滑起身 | [AMP 轮滑](docs/microduck_amp_roller.md) |
| 复现舞蹈、踢腿或一段指定的轮滑动作 | [动作跟踪与评估](docs/source/training/motion_imitation.rst) |
| 在 CPU 上验证自己导出的轮滑 ONNX | [独立 CPU 仿真](sim2sim/README.md) |
| 查参数、换模型、续训、录像或导出场景 | [命令行手册](docs/microduck_cli.md) |
| 修改奖励、观测或注册一个新任务 | [项目结构](docs/source/tutorials.rst) · [任务注册](docs/source/training/rsl_rl.rst) |

## 安装

训练示例面向 Linux、NVIDIA GPU 和 Bash。请使用完整源码和随附的动作数据。
项目默认分支为 `main`，Python 发行包名为 `microduck-rl`，源码仍通过 `mjlab` 导入。
下文默认从包含 `pyproject.toml` 和 `motions/` 的仓库根目录执行。

安装 [uv](https://docs.astral.sh/uv/) 后，按驱动选择一个依赖组。
以下使用 CUDA 12.8。项目默认 Python 3.13，由 uv 管理虚拟环境。

```bash
nvidia-smi
uv sync --locked --extra cu128
uv run --extra cu128 list-envs-microduck
```

应看到下方 8 个任务。使用 `cu130`、`cu126` 或 `cpu` 时，请同步替换后续
`uv run` 中的 `cu128`。完整步骤及 GPU 自检见[安装指南](docs/source/installation.rst)。

## 第一次训练

### 1. 用两个迭代检查环境

```bash
uv run --extra cu128 train-microduck Mjlab-AMP-Flat-Microduck \
  --env.scene.num-envs 64 --agent.max-iterations 2 \
  --agent.logger tensorboard --agent.seed 42 --agent.run-name walk_smoke
```

首次启动需要编译 Warp 内核。看到两轮迭代完成后，检查
`logs/rsl_rl/microduck_amp/<时间戳>_walk_smoke/` 下的 `model_1.pt`、
`params/` 和 ONNX。这一步只验证训练和保存流程，学会行走需要更长的训练。

### 2. 训练步行策略

```bash
uv run --extra cu128 train-microduck Mjlab-AMP-Flat-Microduck \
  --env.scene.num-envs 4096 --agent.seed 42 \
  --agent.logger tensorboard --agent.run-name walk_amp
```

Walk 默认读取 `motions/tracking/microduck/npz/loco_50fps/` 下的全部 NPZ。
显存不足时先降低环境数。另开终端运行
`uv run --extra cu128 tensorboard --logdir logs/rsl_rl` 可查看训练曲线。
示例使用本地 TensorBoard，省略 `--agent.logger` 时默认使用 W&B。

### 3. 播放本次训练的模型

以下 Bash 命令在最新的 `walk_amp` 运行中，按迭代编号选取已保存的模型。
如果只完成了第 1 步，将 `*_walk_amp` 改为 `*_walk_smoke`。

```bash
run=$(ls -d logs/rsl_rl/microduck_amp/*_walk_amp | tail -n 1)
pt=$(ls -v "$run"/model_*.pt | tail -n 1)
uv run --extra cu128 play-microduck Mjlab-AMP-Flat-Microduck \
  --checkpoint-file "$pt" --num-envs 1 --viewer native
```

无桌面环境可选 `--viewer viser`，按终端显示的地址打开浏览器。
没有模型时可用 `--agent zero` 代替 `--checkpoint-file "$pt"` 检查场景。

## 注册任务

**AMP（对抗式运动先验）** 让策略从专家动作学习步态，播放时接收速度指令。
Recovery 在对应步态上增加倒地起身训练，建议从同一步态的稳定策略开始。

| 目标 | 任务 ID | 默认实验目录 |
| --- | --- | --- |
| 步行 | `Mjlab-AMP-Flat-Microduck` | `microduck_amp` |
| 步行起身 | `Mjlab-AMP-Flat-Microduck-Walk-Recovery` | `microduck_amp_walk_recovery` |
| 葫芦步 | `Mjlab-AMP-Flat-Microduck-Roller` | `microduck_amp_roller` |
| 葫芦步起身 | `Mjlab-AMP-Flat-Microduck-Roller-Recovery` | `microduck_amp_roller_recovery` |
| 交替蹬滑  |  开源整理中……
| 交替蹬滑起身  | 开源整理中……
轮滑训练默认读取 `roller_50fps/roller_skating.npz`。
滑行稳定后，可用此实验的检查点[继续训练轮滑起身](docs/microduck_cli.md#续训与起身迁移)。

```bash
uv run --extra cu128 train-microduck Mjlab-AMP-Flat-Microduck-Roller \
  --env.scene.num-envs 2048 --agent.seed 42 \
  --agent.logger tensorboard --agent.run-name skating
```

**Tracking** 按参考动作逐帧跟踪。使用本地文件时，训练传
`--env.commands.motion.motion-file`，播放和评估传 `--motion-file`。
No-State 版本从策略输入移除参考锚点的相对位置和机身线速度，仍需参考动作。

| 目标 | 任务 ID | 默认实验目录 |
| --- | --- | --- |
| 步行模型 | `Mjlab-Tracking-Flat-Microduck` | `microduck_tracking` |
| 步行模型 No-State | `Mjlab-Tracking-Flat-Microduck-No-State-Estimation` | `microduck_tracking_no_state` |
| 轮滑模型 | `Mjlab-Tracking-Flat-Microduck-Roller` | `microduck_tracking_roller` |
| 轮滑模型 No-State | `Mjlab-Tracking-Flat-Microduck-Roller-No-State-Estimation` | `microduck_tracking_roller_no_state` |
| 交替蹬滑  |  开源整理中……

例如，直接使用仓库内的舞蹈动作训练标准版 Tracking。

```bash
motion=motions/tracking/microduck/npz/mimic_50fps/dance.npz
uv run --extra cu128 train-microduck Mjlab-Tracking-Flat-Microduck \
  --env.commands.motion.motion-file "$motion" \
  --env.scene.num-envs 4096 --agent.logger tensorboard --agent.run-name dance
```

AMP 默认训练 30000 轮，Tracking 默认 8000 轮。两类任务都每 1000 轮保存一次，
正常结束时也会保存。每次保存会尝试更新运行目录下的同名 ONNX。

## 在 CPU 上验证轮滑策略

仓库不含预训练权重。完成[轮滑起身训练](docs/microduck_amp_roller.md#roller-recovery)
后，可在原生 MuJoCo 中验证最近导出的 ONNX。下面从俯卧开始，站稳后请求以
0.25 m/s 前进。

```bash
experiment=microduck_amp_roller_recovery
policy=$(ls -t "$PWD"/logs/rsl_rl/"$experiment"/*/*.onnx | head -n 1)
(
  cd sim2sim/microduck
  uv run python sim2sim_microduck.py --policy "$policy" --headless \
    --start prone --vx 0.25 --duration 8 --csv results/recovery.csv
)
```

去掉 `--headless` 可以打开窗口。普通葫芦步策略请从 `--start standing` 开始。
模型接口、按键和跨机器运行方式见[独立仿真说明](sim2sim/microduck/README.md)。

## 项目结构

```text
.
├── pyproject.toml / uv.lock          依赖、版本锁和命令行入口
├── src/mjlab/
│   ├── asset_zoo/robots/microduck/   步行和轮滑 MJCF、网格、关节顺序
│   ├── actuator/servo_bam/Feetech/   HD1910 舵机模型和辨识参数
│   ├── tasks/
│   │   ├── registry.py               任务注册与配置加载
│   │   ├── amp/                      速度控制、步态判别器和恢复课程
│   │   └── tracking/                 参考动作跟踪、奖励和评估
│   ├── scripts/microduck/            训练、播放、评估和数据转换入口
│   ├── envs/ managers/ scene/ sim/   环境、管理器、场景与仿真
│   └── rl/ viewer/                   RSL-RL 适配、模型导出和可视化
├── motions/tracking/microduck/       30 fps CSV 和 50 Hz NPZ
├── sim2sim/microduck/                轮滑策略的独立 CPU 仿真包
├── USER_CLI/tracking/                Tracking 命令速查
├── docs/                             训练指南和框架参考
├── tests/                            自动化测试
└── logs/rsl_rl/                      本地训练结果，首次运行后生成
```

两套模型均以 50 Hz 控制 14 个
[HD1910 BAM 舵机](src/mjlab/actuator/servo_bam/Feetech/README.md)。
轮滑模型还有 4 个被动轮。模型选择和关节顺序见[资产说明](src/mjlab/asset_zoo/README.md)。

**请单独备份训练结果。** Git 忽略 `logs/`。保留 `.pt` 用于续训，保留
`params/` 和对应动作数据用于复现实验。AMP 与 Tracking 的 ONNX 输入不同，
sim2sim 仅支持轮滑 AMP 和轮滑起身策略。

## 本地查阅文档

```bash
uv run --extra cu128 --group docs sphinx-build -W -j auto docs docs/_build
```

打开 `docs/_build/index.html` 即可浏览训练手册和 mjlab 框架 API。

## 开发与许可

[开发说明](CONTRIBUTING.md)包含测试和本地文档构建方法。
[更新记录](docs/source/changelog.rst)列出了 Microduck-RL 的主要功能。

项目沿用 [Apache 2.0](LICENSE)。框架沿用了
[Isaac Lab](https://github.com/isaac-sim/IsaacLab) 的管理器设计，
使用 [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) 加速仿真。
`src/mjlab/utils/lab_api/` 中来自 Isaac Lab 的代码保留 BSD-3-Clause 许可，
BAM 代码保留[原许可证](src/mjlab/actuator/servo_bam/Feetech/LICENSE)。
引用 mjlab 请参阅 [CITATION.cff](CITATION.cff) 和
[框架论文](https://arxiv.org/abs/2601.22074)。
