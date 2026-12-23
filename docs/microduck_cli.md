# Microduck 命令行手册

以下示例使用 Bash，在仓库根目录运行。依赖组与[安装时](source/installation.rst)
保持一致。完整任务 ID 可直接从列表复制，大小写和连字符要一致。

```bash
uv run --extra cu128 list-envs-microduck
uv run --extra cu128 train-microduck Mjlab-AMP-Flat-Microduck --help
uv run --extra cu128 play-microduck Mjlab-AMP-Flat-Microduck --help
uv run --extra cu128 evaluate-microduck Mjlab-Tracking-Flat-Microduck --help
```

## 入口速查

| 命令 | 用途 |
| --- | --- |
| `list-envs-microduck` | 列出名称中含 Microduck 的注册任务 |
| `train-microduck` | 从头训练、从检查点续训或迁移到起身任务 |
| `play-microduck` | 播放本地或 W&B 策略，也能用零动作和随机动作查看场景 |
| `evaluate-microduck` | 只接受 4 个 Tracking 任务，计算跟踪误差和成功率 |
| `csv-to-npz-microduck` | 从 21 列 CSV 生成 50 Hz NPZ，可渲染参考动作 |
| `export-scene-microduck` | 导出步行机器人或指定任务的 MJCF 和网格 |
| `visualize-terrain-microduck` | 启动地形查看器，可选 Microduck 或 Microduck Roller |
| `viz-nan-microduck` | 在 Viser 中逐步检查发生 NaN 前的仿真状态 |

根项目还提供 5 个通用入口。`train` 和 `play` 与专用入口共用训练和播放逻辑。
`list-envs --keyword Roller` 可按关键词筛选，`export-scene` 还接受实体工厂导入路径，
`viz-nan` 与 `viz-nan-microduck` 使用同一查看器。入口定义在根目录
`pyproject.toml` 的 `[project.scripts]` 中。

在自动化脚本中请优先使用 `list-envs-microduck`。通用的 `list-envs` 会把
匹配数量作为进程退出码。例如筛选 Roller 得到 4 个任务时，退出码也为 4，
会使启用了 `set -e` 的 Bash 脚本提前退出。

## 训练

将任务 ID 放在命令名之后，再传该任务的参数。下面训练轮滑葫芦步，
默认读取 `roller_skating.npz`。

```bash
task=Mjlab-AMP-Flat-Microduck-Roller
uv run --extra cu128 train-microduck "$task" \
  --env.scene.num-envs 2048 --agent.seed 42 \
  --agent.logger tensorboard --agent.run-name skating
```

| 参数 | 含义 |
| --- | --- |
| `--env.scene.num-envs 2048` | 每张 GPU 的并行环境数。Walk 和 Tracking 配置初值为 1，建议显式指定 |
| `--gpu-ids '[0]'` | 使用第一张可见 GPU。双卡写 `'[0, 1]'`，全部可见卡写 `all`，CPU 写 `None` |
| `--agent.max-iterations 8000` | 本次新增的迭代数。AMP 默认 30000，Tracking 默认 8000 |
| `--agent.save-interval 1000` | 保存模型的迭代间隔 |
| `--agent.seed 42` | 训练随机种子，多卡进程按 rank 增加 |
| `--agent.logger tensorboard` | 使用本地日志。默认值为 `wandb` |
| `--agent.experiment-name my_amp` | 覆盖实验目录名，会影响默认续训查找位置 |
| `--agent.run-name skating` | 追加在本次运行目录时间戳后的名称 |
| `--log-root /data/runs` | 自定义日志根目录，默认 `logs/rsl_rl` |
| `--agent.algorithm.learning-rate 3e-4` | 设置 PPO 学习率 |
| `--video True --video-interval 2000 --video-length 200` | 每 2000 个环境步录制 200 步，保存在 `videos/train/` |
| `--enable-nan-guard True` | 开启 NaN 检测和状态转储 |

布尔值写成 `True` 或 `False`。训练参数按配置层级用点分隔，字段名中的下划线
写成连字符。例如 `env.scene.num_envs` 对应 `--env.scene.num-envs`。

### 选择动作数据

| 任务 | 训练 | 本地播放和评估 |
| --- | --- | --- |
| AMP | 使用配置内的专家数据，或用 `--agent.algorithm.amp.dataset.motion-dir` 选择文件或目录 | 播放只传 `.pt`，行为指标见训练日志 |
| Tracking | `--env.commands.motion.motion-file` 指向单个 NPZ | 同时传 `--motion-file` 和 `--checkpoint-file` |

步行 AMP 默认加载 `loco_50fps/` 顶层的全部 NPZ。轮滑 AMP 默认读取
`roller_50fps/roller_skating.npz`。指定目录时会混合该目录的所有 NPZ。只做 PPO 对照时，可加
`--agent.algorithm.amp.enabled False` 并设置独立的实验名。
跟踪动作转换流程见[动作跟踪指南](source/training/motion_imitation.rst)。

## 查找训练结果

默认路径中，实验目录由任务决定，运行目录由时间戳和用户指定的运行名决定。

```text
logs/rsl_rl/microduck_amp_roller/<时间戳>_skating/
├── params/env.yaml                 启动时的环境配置
├── params/agent.yaml               启动时的算法和训练配置
├── model_<迭代编号>.pt             可续训的检查点
├── <时间戳>_skating.onnx           最近成功导出的策略
└── events.out.tfevents.*           选择 TensorBoard 时生成
```

按上面的运行名选取最近一次训练，再按迭代编号选取模型。
以下命令在同一个终端执行。也可手动将 `pt` 设为已有检查点的完整路径。

```bash
experiment=microduck_amp_roller
run=$(ls -d logs/rsl_rl/"$experiment"/*_skating | tail -n 1)
pt=$(ls -v "$run"/model_*.pt | tail -n 1)
printf '%s\n' "$pt"
```

另开终端运行 `uv run --extra cu128 tensorboard --logdir logs/rsl_rl` 查看训练曲线。
使用 W&B 时先执行 `uv run --extra cu128 wandb login`，训练时传
`--agent.logger wandb --agent.wandb-project microduck`。W&B 模型可通过
`--wandb-run-path` 指定 `实体名/项目名/运行ID`，用 `--wandb-checkpoint-name`
选择具体文件。Tracking 如果使用本地 NPZ，播放时仍请明确传入该文件。

## 播放与录制

```bash
uv run --extra cu128 play-microduck Mjlab-AMP-Flat-Microduck-Roller \
  --checkpoint-file "$pt" --viewer native --num-envs 1
```

- `--viewer auto` 根据显示环境选择桌面窗口或 Viser。需要浏览器时使用
  `--viewer viser`，按终端给出的地址访问。
- `--record-video True` 适用于加载策略的 Native 窗口。关闭窗口后在检查点同目录
  查看带时间戳的 60 fps MP4。可加 `--video-width 1280 --video-height 720`。
- `--video True --video-length 300` 使用离屏渲染，保存到 `videos/play/`。
  这项参数控制录像长度，播放窗口仍需自行关闭。
- `--agent zero` 或 `--agent random` 可代替检查点检查场景。Tracking 仍需参考动作。
  `--no-terminations True` 可暂时禁用终止条件。
- 播放和评估使用 `--num-envs`、`--device cpu` 或 `--device cuda:0`。
  查看器快捷键见[查看器参考](source/viewers.rst)。

## 续训与起身迁移

同任务续训时，给出带目录的检查点路径，避免误选其他运行。
下面从葫芦步模型继续训练 5000 轮，写入新运行目录。

```bash
uv run --extra cu128 train-microduck Mjlab-AMP-Flat-Microduck-Roller \
  --env.scene.num-envs 2048 --agent.resume True --agent.load-checkpoint "$pt" \
  --agent.max-iterations 5000 --agent.logger tensorboard \
  --agent.run-name skating_resume
```

如需在相同步态上加入倒地起身训练，可以把原 `pt` 直接传给 Recovery 任务。

```bash
task=Mjlab-AMP-Flat-Microduck-Roller-Recovery
uv run --extra cu128 train-microduck "$task" \
  --env.scene.num-envs 2048 --agent.resume True --agent.load-checkpoint "$pt" \
  --agent.max-iterations 8000 --agent.logger tensorboard \
  --agent.run-name skating_recovery
```

起身训练会写入 `microduck_amp_roller_recovery/`。
首次从基础策略迁移时会尝试采集起身示范，后续使用带当前课程记录的恢复模型
可延续课程。不要用 Walk 模型初始化 Roller，也不要混用 Tracking 的两种观测维度。

如果只指定文件名或正则，训练器会在实验目录中按 `--agent.load-run` 匹配运行，
再用 `--agent.load-checkpoint` 匹配文件。跨实验迁移时请使用带目录的路径。
见[步行起身](microduck_amp.md#walk-recovery)和[轮滑起身](microduck_amp_roller.md#roller-recovery)。

## 导出策略与场景

保存检查点时自动尝试导出 ONNX。若控制台显示 `ONNX export failed`，训练仍会继续，
目录内的旧 ONNX 可能对应更早的迭代。保留 `.pt`、参数和动作数据，单独备份
`logs/`。每次成功导出都会更新同名 ONNX。

- AMP 的输入为 `obs`，输出为 `actions`，恢复时速度指令的暂停和恢复由外部程序处理。
- Tracking 还需要 `time_step`，并输出参考关节和刚体状态。请使用对应的控制程序。
- 要检查场景几何和碰撞，可导出 XML 和网格。场景导出不含策略和 Python 舵机计算逻辑。

**场景导出会删除并重建目标目录。** 用新的临时目录存放结果，避免选到源码或日志目录。

```bash
out=$(mktemp -d)
uv run --extra cu128 export-scene-microduck microduck --output-dir "$out/walk"
uv run --extra cu128 export-scene-microduck Mjlab-AMP-Flat-Microduck-Roller \
  --output-dir "$out/roller"
ls "$out/roller"
```

## 调试

```bash
uv run --extra cu128 visualize-terrain-microduck
```

在网页中切换机器人和地形预设。当前注册任务均为平地任务。
如果开启 NaN 检测并已生成转储，使用下列命令逐步查看异常前的状态。

```bash
uv run --extra cu128 viz-nan-microduck /tmp/mjlab/nan_dumps/nan_dump_latest.npz
```

同目录的匹配模型文件也要保留。更多信息见
[NaN 检测](source/debugging/nan_guard.rst)和[场景导出](source/debugging/export_scene.rst)。
