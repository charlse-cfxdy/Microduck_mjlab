# Microduck 平地 AMP 轮滑

先完成[安装与环境自检](source/installation.rst)，再用仓库提供的葫芦步动作
[训练和播放](#训练和播放)。第一阶段练习起滑、前滑、后滑、转向和停稳。
滑行稳定后，用第一阶段的检查点继续训练[轮滑起身](#roller-recovery)。

| 阶段 | 任务 ID | 实验目录（相对 `logs/rsl_rl/`） |
| --- | --- | --- |
| 葫芦步 | `Mjlab-AMP-Flat-Microduck-Roller` | `microduck_amp_roller` |
| 轮滑起身 | `Mjlab-AMP-Flat-Microduck-Roller-Recovery` | `microduck_amp_roller_recovery` |

机器人使用 [robot_rollers.xml](../src/mjlab/asset_zoo/robots/microduck/mjcf/robot_rollers.xml)。
训练和播放均使用每轮一个椭球胎面的模型。

[roller_env_cfgs.py](../src/mjlab/tasks/amp/config/microduck/roller_env_cfgs.py)
调用 [walk_env_cfgs.py](../src/mjlab/tasks/amp/config/microduck/walk_env_cfgs.py)
生成独立配置，覆盖机器人、速度指令、传感器、判别器特征、奖励和随机化。

## 专家数据

两个阶段都读取 `motions/tracking/microduck/npz/roller_50fps/roller_skating.npz`。
仅在需要从 CSV 重新生成数据时运行以下命令。输出写到临时目录，保留原始根高度。

```bash
out=$(mktemp -d)
uv run --extra cu128 csv-to-npz-microduck \
  --input-file motions/tracking/microduck/csv/roller_30fps/roller_skating.csv \
  --output-file "$out/roller_skating.npz" \
  --input-fps 30 --output-fps 50 --rollers True --root-z-offset 0 --device cpu
```

更换数据时可用
`--agent.algorithm.amp.dataset.motion-dir "$out/roller_skating.npz"` 选择新葫芦步文件。
如果传入整个目录，将混合其中所有 NPZ。每个文件需包含具名的主动关节、
身体和四个被动轮状态。轮速由转换脚本按轮心速度、半径和轮轴运动估计。
训练只在参考初始化时写入轮角和轮速，随后由仿真自由滚动。

## 训练和播放

```bash
uv run --extra cu128 train-microduck Mjlab-AMP-Flat-Microduck-Roller \
  --env.scene.num-envs 2048 --agent.seed 42 \
  --agent.logger tensorboard --agent.run-name skating
```

默认训练 30000 轮，每 1000 轮保存 checkpoint，并在运行目录中更新 ONNX。
使用 W&B 时将 `--agent.logger tensorboard` 换成 `--agent.logger wandb`。
通用入口 `train` 和 `play` 也可使用。更多参数见[命令行手册](microduck_cli.md)。
播放从默认站姿起步，只需 checkpoint。

```bash
task=Mjlab-AMP-Flat-Microduck-Roller
experiment=microduck_amp_roller
ckpt=$(ls -t logs/rsl_rl/"$experiment"/*/model_*.pt | head -n 1)
uv run --extra cu128 play-microduck "$task" \
  --checkpoint-file "$ckpt" --num-envs 1 --viewer native
```

续训时沿用上面的 `task` 和 `ckpt`。可以从运行目录的 `params/agent.yaml` 核对
`motion_dir`，确认模型使用的专家文件。下例额外训练 5000 轮。

```bash
uv run --extra cu128 train-microduck "$task" \
  --env.scene.num-envs 2048 --agent.seed 42 --agent.resume True \
  --agent.load-checkpoint "$ckpt" --agent.max-iterations 5000 \
  --agent.logger tensorboard --agent.run-name roller_amp_resume
```

## Roller Recovery

[roller_env_cfgs.py](../src/mjlab/tasks/amp/config/microduck/roller_env_cfgs.py)
中的 `microduck_roller_recovery_env_cfg` 在葫芦步任务上增加倒地恢复训练。
专家文件、指令范围、随机化、滑行奖励和判别器更新频率保持不变。
用普通 Roller 检查点初始化，或用 Roller Recovery 检查点续训。
步行和轮滑任务的 critic 和判别器维度不同，不能跨模型直接续训。

轮滑起身的高度阈值、奖励门控、收腿和伸腿目标角（`ROLLER_TUCK`、`ROLLER_RISE`）
都在该文件的 Roller Recovery 部分。Walk 和 Roller 共用的起点采样、翻身示范、
恢复奖励和课程见 [microduck_cfg.py](../src/mjlab/tasks/amp/mdp/recovery/microduck_cfg.py)。
示范时序、拟合次数和归一化校准见 [rl_cfg.py](../src/mjlab/tasks/amp/config/microduck/rl_cfg.py)。

在仓库根目录执行下面的命令。示例按修改时间取最新文件。开始迁移前，请播放并确认 `ckpt` 对应的基础策略已经能稳定滑行。

```bash
# 葫芦步
task=Mjlab-AMP-Flat-Microduck-Roller-Recovery
experiment=microduck_amp_roller
ckpt=$(ls -t logs/rsl_rl/"$experiment"/*/model_*.pt | head -n 1)
uv run --extra cu128 train-microduck "$task" \
  --env.scene.num-envs 2048 --agent.seed 42 \
  --agent.resume True --agent.load-checkpoint "$ckpt" \
  --agent.max-iterations 8000 --agent.logger tensorboard \
  --agent.run-name roller_skating_recovery_v1
```

这条命令追加训练 8000 轮，保存到 `logs/rsl_rl/microduck_amp_roller_recovery/`。
在同一终端运行下方命令播放。续训时把新的 `ckpt` 传给上面的训练命令。

```bash
ckpt=$(ls -t logs/rsl_rl/"${experiment}_recovery"/*/model_*.pt | head -n 1)
uv run --extra cu128 play-microduck "$task" \
  --checkpoint-file "$ckpt" --num-envs 8 --viewer native
```

播放保留混合起点，倒地组采用完整倒地姿态。普通滑行组从默认站姿起步。
同一个 actor 负责滑行和起身，保持 51 维输入和 14 维输出。部署时，控制端需按
恢复判据暂停速度指令并在站稳后恢复。ONNX 只导出策略，不包含环境的状态判断。
可用[独立 CPU 仿真](source/installation.rst)验证导出的策略。

### 恢复训练与评估

- 40% 普通滑行，10% 半蹲，20% 俯卧，12% 仰卧，左右侧卧各 9%。
  仅普通滑行组以 80% 概率尝试专家初始化。半蹲和倒地组按轮滑模型的碰撞体计算
  离地高度，四个轮子从静止开始。自然跌倒时保留轮速，全程没有轮轴制动或辅助力。
- 首次迁移普通模型时，在轮滑仿真中采集 156 步示范。仰卧和侧卧先用头撑地、
  翻到俯卧、回正。双脚外展收腿 29 步，伸腿和颈部配平 12 步，再交给原策略。
  只有成功起身并在末帧保持滑行状态的恢复片段才参与拟合，同时保留普通滑行样本。
  控制台的 `[Recovery] Kept` 依次给出俯卧、仰卧、右侧卧、左侧卧的示范数。
  葫芦步旧策略在直立状态下的重力投影和颈部观测变化较小。首次迁移时，训练器按
  1:1 合并原 actor 和保留示范的观测统计量，保留原样本计数，再做 3000 次监督更新。
  迁移时保留原 critic 和判别器。
  已有恢复课程的 checkpoint 会恢复课程计数并跳过示范和校准。指定
  `--agent.demo.updates 0` 可禁用拟合。播放时无需示范或专家文件。
- 倾角超过 40° 或基座低于 9 cm 即进入恢复，8 秒内未站稳则终止。
  倾角小于 25° 且基座高于 10.3 cm 连续 0.2 秒后恢复原速度指令。
  只有重置时安排的恢复可获得起身奖励，首次站稳合计连续 0.6 秒才发放成功奖励。
  滑行中每次跌倒扣 0.5 分，重新起身不能再领起身奖励。
- 恢复期间冻结速度指令计时，暂停速度跟踪、存活和步态奖励，清除速度、轮组支撑和
  双脚前后偏移历史。关节和动作约束继续生效。恢复后连续 5 帧都处于滑行状态且
  命令一致时，AMP 才重新计算风格奖励并写入回放池。
- 四方向各自升级，沿用 [Walk Recovery 的课程](microduck_amp.md#起身课程和奖励)。
  观察 `Curriculum/recovery/{front,back,right,left}_full_rate` 和对应样本量。
  结合 `Episode_Metrics/walk_falls` 检查滑行中再次跌倒的次数，结合
  `AMP/ready_fraction` 和播放表现确认恢复后还能正常滑行。

## 第一阶段的参数

每次采样有 10% 的概率给出全零站立指令。其余指令独立均匀采样纵向速度
（−0.25～0.55 m/s）和偏航角速度（−0.50～0.50 rad/s）。横向速度指令始终为零。
播放时沿用这个速度范围。

使用 `roller_skating.npz`、57 帧速度标签和默认匹配容差，运动指令匹配率估计为
78.3%。该估计按各采样网格在指令范围内的面积加权，排除站立指令。
当指令没有匹配窗口或超出网格时，有效策略窗口仍进入判别器回放池，
按原比例混合任务奖励和风格奖励。判别器训练时从该任务的全部有效专家窗口
中按文件权重随机抽样。默认每个任务只加载一个文件，各有效窗口等概率。
训练日志中的 `AMP/matched_fraction` 包含站立指令。

| 设置 | 默认值 |
| --- | --- |
| 时间 | 指令保持 10～12 s，训练回合 20 s，物理步长 5 ms，每 4 步决策一次 |
| 仿真 | implicitfast，椭圆摩擦锥，impratio 20，每轮 condim 6 |
| 初始化 | 80% 尝试按当前指令采样专家窗口中心帧，其余从默认站姿起步 |
| AMP | 连续 5 帧，每帧 52 维，任务权重 0.55，风格权重 0.45，风格缩放 5 |
| 速度匹配容差 | 前向 0.04 m/s，横向 0.02 m/s，偏航 0.06 rad/s |
| 接触随机化 | 胎面滑动摩擦 0.8～1.2，滚动摩擦与轮轴阻尼各乘 0.8～1.2，保留扭转摩擦 |
| 舵机随机化 | 沿用 [Walk 训练设置](microduck_amp.md#训练随机化)，供电 7.4～8.0 V，负载压降后最低 7.0 V，指令延迟 15～30 ms |
| 其他扰动 | 躯干质量和惯量 ±5%，躯干和头部质心各轴 ±2 mm，IMU 安装误差最多 3°，关闭推动 |

专家标签与速度奖励均使用仅随航向旋转的水平坐标系和绕世界 Z 轴的角速度。
速度窗口取 57 帧，即 1.14 s。滑行时三轴奖励按窗口平均速度评分，各保留 5%
瞬时反馈。站立时三轴都用瞬时反馈。指令变化或环境重置会清空相应的速度窗口。
每轮训练更新判别器 5 次。轮子离地、单脚支撑和机身竖直速度的奖励权重分别为
−0.8、0.3 和 −0.5。可对比 `vy_mae` 和 `vy_window_mae` 区分左右摆动和持续漂移。

参考初始化与判别器共用过滤后的专家数据。找不到匹配窗口时从默认站姿开始。
参考帧的水平位置移到环境原点，保留根高度、姿态、速度及 18 个关节状态。
回合内换指令不重设机器人。消融时可分别使用以下选项。

- `--env.commands.twist.reference-start-probability 0` 让所有环境从静止起步。
- `--agent.algorithm.amp.sampler.conditional-sampling False` 关闭判别器的速度匹配，
  保留按指令匹配的参考初始化。
- `--agent.algorithm.amp.enabled False` 使用纯 PPO，从默认站姿起步，无需专家数据。

## 网络和指标

Actor 输入依次为角速度 3、重力投影 3、相对默认关节角 14、关节速度 14、
上一步动作 14、速度指令 3，共 51 维。输出为 14 个 HD1910 BAM 舵机的动作。
舵机使用固件增益 `kp_fw=5.0`。关节顺序与 Walk 一致，按左腿 5、颈头 4、右腿 5 排列。
位置目标为 `default_joint_pos + 0.25 × action`，单位 rad。部署时读取 Roller
ONNX 中的默认关节角。四个轮子均为被动关节，轮速和接触信息仅用于训练。
Critic 为 74 维。判别器在 Walk 特征上增加 3 维机身局部线速度，
关键点改用左右轮架与髋部，排除被动轮角和轮速。

- 结合 `AMP/matched_fraction` 和 `Metrics/twist/reference_start` 检查数据覆盖和参考起步比例。
- `AMP/fallback_fraction` 是全部环境步中历史有效且需随机回退的比例。
  当 `AMP/ready_fraction` 大于零时，两者相除得到有效策略窗口中的回退比例。
- 在 `Episode_Metrics/` 下查看 `vx_window_mae`、`vy_window_mae` 和
  `yaw_rate_window_mae`，结合播放表现检查起滑、前滑、后滑和转向。
- `wheel_lateral_slip` 与 `wheel_rolling_slip` 按受力轮的接触点速度计算，单位 m/s。
  轮心前进时，轮子转动可以抵消接触点速度。正常纯滚动的滑移接近零。
- 观察葫芦步时，结合换重和单脚支撑奖励，留意是否出现额外抬脚。
  `support_switch_rate` 记录每秒主承重侧切换次数。单轮竖直载荷超过 0.1 N 才计入，
  一侧载荷占比大于 70% 时判定该侧主承重。停止和腾空会中断计时。
  奖励只计间隔为 0.30～0.90 s 的换重，峰值为 0.57 s。第 5000 至 32000 个控制步
  将该项系数从 0.2 线性增加到 1。另有单脚支撑时长奖励，峰值为 0.13 s。
- 对比 `left_support_ratio` 与 `right_support_ratio` 判断单脚支撑是否对称，
  同时看 `double_support_ratio`、`flight_ratio` 和 `feet_separation`。
  左右轮组的横向距离在 0.09～0.16 m 内、躯干俯仰在 −0.05～0.38 rad 内免受对应惩罚。
