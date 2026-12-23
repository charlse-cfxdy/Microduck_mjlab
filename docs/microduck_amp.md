# Microduck 平地 AMP 行走

初次使用先完成[安装与环境自检](source/installation.rst)。
直接使用仓库内的 NPZ 时，可跳到[从头训练](#从头训练)。已经能稳定行走的
策略可以继续训练[倒地起身](#walk-recovery)。其他命令见[命令行手册](microduck_cli.md)。

任务 `Mjlab-AMP-Flat-Microduck` 使用 Walk 模型。策略接收机身坐标系速度指令，
专家步态供训练时的判别器使用。播放和部署时，策略根据机器人观测与速度指令输出动作，
无需指定参考动作或帧号。

## 准备数据

在本仓库根目录运行 `uv sync --locked --extra cu128`。下文以 CUDA 12.8 为例。
用 `uv run --extra cu128 list-envs-microduck` 可以确认任务已注册。

仓库附带 Microduck 专家数据。`logs/` 保存本地训练结果，由 Git 忽略。
仅播放已有策略时，只需准备对应的 `.pt`，可直接跳到[播放](#播放)。
AMP 用速度指令选择专家窗口，训练和播放均无需 `--motion-file`。

- 已有 50 Hz 的 Walk 专家文件时，放入
  `motions/tracking/microduck/npz/loco_50fps/walk_sim.npz`。
- 已有 30 fps 步行实录时，按下表准备 21 列 CSV。位置单位为米，关节角单位为弧度，
  关节方向与 Walk XML 一致。带表头时按名称重排，无表头时须严格遵循下列顺序。

| 列号（从 1 开始） | 内容 |
| --- | --- |
| 1～3 | `root_pos_x`、`root_pos_y`、`root_pos_z` |
| 4～7 | `root_rot_x`、`root_rot_y`、`root_rot_z`、`root_rot_w` |
| 8～12 | `left_hip_yaw`、`left_hip_roll`、`left_hip_pitch`、`left_knee`、`left_ankle` |
| 13～16 | `neck_pitch`、`head_pitch`、`head_yaw`、`head_roll` |
| 17～21 | `right_hip_yaw`、`right_hip_roll`、`right_hip_pitch`、`right_knee`、`right_ankle` |

以下命令将新 NPZ 写入临时目录，保留原 CSV、根高度和仓库内已有的专家文件。
若要用它训练，请在训练命令末尾加 `--agent.algorithm.amp.dataset.motion-dir "$out"`。

```bash
out=$(mktemp -d)
uv run --extra cu128 csv-to-npz-microduck \
  --input-file motions/tracking/microduck/csv/loco_30fps/walk.csv \
  --output-file "$out/walk_sim.npz" \
  --input-fps 30 --output-fps 50 --root-z-offset 0.0 --device cpu
```

训练默认加载 `loco_50fps/` 下所有 `.npz`，不递归读取子目录。只想使用 `walk_sim` 时，
可直接把 `--agent.algorithm.amp.dataset.motion-dir` 指向对应的单个 NPZ。
如果混合多个片段，可在配置中将不需要的文件权重设为 0。

## 从头训练

```bash
uv run --extra cu128 train-microduck Mjlab-AMP-Flat-Microduck \
  --env.scene.num-envs 4096 --agent.seed 42 \
  --agent.logger tensorboard --agent.run-name walk_amp
```

显存不足时可减少环境数。默认训练 30000 轮，每 1000 轮保存一次
checkpoint，正常结束时也保存最后一次迭代的模型。输出保存在
`logs/rsl_rl/microduck_amp/<时间戳>_walk_amp/`。每次保存时，同目录下以运行目录命名的
ONNX 会更新为当前策略。`params/env.yaml` 和 `params/agent.yaml` 记录实际启动参数。

本地日志可用 `uv run --extra cu128 tensorboard --logdir logs/rsl_rl/microduck_amp`
查看。使用 W&B 时，先运行 `uv run --extra cu128 wandb login`，再把训练命令中的
`--agent.logger tensorboard` 改为 `--agent.logger wandb`。
使用 `train`、`play` 也能运行此任务。

## 播放

以下命令按修改时间选取上面 `walk_amp` 训练产生的最新模型。
使用其他运行名或从其他机器复制的模型时，直接将 `ckpt` 设为对应的 `.pt` 路径。

```bash
ckpt=$(ls -t logs/rsl_rl/microduck_amp/*_walk_amp/model_*.pt | head -n 1)
uv run --extra cu128 play-microduck Mjlab-AMP-Flat-Microduck \
  --checkpoint-file "$ckpt" --num-envs 1 --viewer native
```

使用 `--viewer viser` 可通过 Twist 控件手动输入前进、横移和转向指令。

## Walk Recovery

`Mjlab-AMP-Flat-Microduck-Walk-Recovery` 用同一策略学习行走和倒地起身。
沿用 Walk 的 51 维 actor 输入、62 维 critic 输入、14 个 HD1910 BAM 舵机、
`kp_fw=5`、动作缩放 0.25 rad 和 50 Hz 控制频率。只需上面的步行专家数据。

### 从 Walk 迁移或继续训练

建议从行走稳定的 Walk 策略初始化，也可以加载对应的 Walk Recovery 检查点。新日志和模型写入
`logs/rsl_rl/microduck_amp_walk_recovery/`，原模型保留。

```bash
ckpt=$(ls -t logs/rsl_rl/microduck_amp/*_walk_amp/model_*.pt | head -n 1)
uv run --extra cu128 train-microduck Mjlab-AMP-Flat-Microduck-Walk-Recovery \
  --env.scene.num-envs 4096 --agent.seed 42 \
  --agent.resume True --agent.load-checkpoint "$ckpt" \
  --agent.max-iterations 8000 --agent.logger tensorboard \
  --agent.run-name walk_recovery_v4
```

示例按修改时间选择最近保存的 `walk_amp` 模型。如果控制台输出
`No successful demonstrations`，说明本次没有可用的起身示范，训练器会跳过模仿更新。
先播放基础模型确认已走稳，再把 `ckpt` 指向选定的模型路径。
每 1000 轮保存一次，`max-iterations` 表示追加轮数。续训请保持每轮采样步数一致。
如果旧模型已在行走中反复摔倒，选用行为变化前的 checkpoint 续训。加载既有的
四方向课程时会保留等级和计数。新奖励在训练进程启动时生效，旧权重的播放动作
不会因修改训练奖励而改变。

### 训练示范

首次迁移 Walk、v1 或 v2 时，训练器在仿真中采集 147 步示范。所有关节角均为
舵机目标，仿真自行计算接触与翻身。示范期间保持正常物理步长和舵机延迟。

| 初始姿态 | 示范动作，按 50 Hz 控制步数计 |
| --- | --- |
| 俯卧 | 保留原来的双腿收拢 19 步 |
| 偏斜俯卧 | 先用默认关节目标回正 9 步，再收腿 19 步 |
| 仰卧 | 用头部撑地 16 步，侧翻 19 步，回正 17 步，再收腿 19 步 |
| 左右侧卧 | 按落地侧使用镜像的撑地和翻身目标，时序与仰卧相同 |

上述动作结束后交给旧策略。对于后仰和侧摔，在收腿前必须先检测到头部支撑、
再检测到俯卧。训练器只保留按顺序完成、首次起身站稳且片段结束时处于行走模式的
示范，同时保留普通步行样本。检查控制台的 `[Recovery] Kept`，四个数依次是
俯卧、仰卧、右侧卧、左侧卧的成功示范数。

训练器先用 1500 次监督更新拟合 actor 均值网络，清空该网络的旧 Adam 状态，
保留归一化、动作标准差、critic 和判别器。示范不写入 PPO 或 AMP 回放。
从零训练、没有成功倒地示范或指定 `--agent.demo.updates 0` 时跳过监督更新。
v3 及以后的模型续训恢复四方向课程，跳过示范。PPO、播放和导出都由策略自主输出动作，
不需要外部程序播放这些示范，也无需给 actor 添加接触传感器。

### 起身课程和奖励

训练起点为站立 40%、半蹲 10%、俯卧 20%、仰卧 12%、左右侧卧各 9%。
俯卧起点中 25% 取自 v2 卡住时的左右不对称姿态及其镜像。
其余俯卧从前倾 32°～45° 开始，逐步过渡到完整俯卧。仰卧和侧卧从水平倒地开始。
四个方向各 10 级，每级的常规倒地起点中一半增加躯干和关节扰动，随等级逐步扩大。
每个方向 70% 取当前级、20% 取前一级、10% 取最后一级。第 0 级的前一级仍取第 0 级。
每个方向在当前级累计至少 256 个有效结果、训练至少 200 轮且通过率达到 45% 才升级。
回合重置时结算。超时计失败，尚未判定的截断样本排除。

- 只有重置时抽中的半蹲或倒地起点可以获得起身奖励。首次恢复速度命令后，
  同一回合再摔倒也无法重新领取姿态、高度、支撑、翻身和站稳奖励。
  站立开局没有这组奖励。自然跌倒仍允许起身并继续执行原速度命令。
- 每次从行走进入恢复扣 0.5 分（`walk_fall` 权重 −25，控制步长 0.02 秒）。
  环境安排的起身不扣这笔分。恢复期间暂停存活奖励，保留倒地与停滞惩罚。
- 倾角超过 40° 或躯干低于 8 cm 时进入恢复，半蹲和倒地初始化直接进入恢复。
  恢复时速度命令归零，暂停重采样、跟踪、步态、躯干角速度和腿躯干接触惩罚。
  关节限位、动作平滑和扭矩约束保留。8 秒内未站稳则终止，训练回合最长 20 秒。
- 后仰和侧摔先奖励向俯卧旋转的进展。头部 `jaw_soft` 对地竖直接触力绝对值在每步
  4 个物理子步上取平均，躯干倾角大于 60° 且未俯卧时连续 2 步超过 0.4 N 确认撑地。
  随后重力在机身坐标系满足 `gx > 0.8` 和 `abs(gy) < 0.5` 连续 3 步确认俯卧。
  两阶段分别一次性奖励 0.2 和 0.5，撞击越大不会多得分。跳过翻身直接站起来仍
  恢复速度命令，但不计课程成功，也不给站稳奖励。
- 俯卧起身奖励倾角余弦和躯干高度的净进展，权重分别为 75 和 300，
  高度截在 0.115 m。俯卧方向连续 0.5 秒在直立度和高度上没有明显进展时，
  额外施加 −0.75 的停滞惩罚。倒地惩罚 −0.35，站稳一次性奖励权重 50。
  这些权重均乘控制步长 0.02。
  恢复探索标准差为 `sqrt(std_walk² + 0.35²)`，常规行走沿用学习到的标准差。
- 倾角低于 25° 且躯干高于 9 cm 连续 0.2 秒后恢复原速度命令。
  速度误差窗口重新积累，连续 3 帧符合步行条件且命令相同后恢复 AMP。
  课程要求第一次站稳后继续满足姿态条件，合计连续 0.6 秒才算通过，
  同时发放一次站稳奖励。如果中途失稳，该回合不再补发。
  以上分值为任务分，符合 AMP 条件的步还会按 60% 任务和 40% 风格混合。

重点查看 `Curriculum/recovery/` 下的指标。四方向用 `front`、`back`、`right`、`left` 标记。
`*_level` 和 `*_rate` 是当前级别及其通过率，`*_full_rate` 和
`*_full_trials` 是最后一级的累计通过率和样本数。它们来自带随机化和探索的训练回合。
`Episode_Metrics/walk_falls` 统计每回合从行走进入恢复的次数，包含短暂失稳，
排除重置时安排的起身。结合 `Episode_Metrics/recovery_fraction` 和
`AMP/ready_fraction` 检查策略是否还能持续行走。
`Episode_Metrics/recovery_attempts` 与 `recovery_successes` 统计每回合的尝试和
恢复速度命令的成功次数，包括半蹲、倒地起点和行走中的恢复。自然跌倒需连续倾斜
超过 40° 达 0.5 秒才计一次尝试。成功次数可以大于一，站稳奖励每回合最多一次。
这些值不能直接代表运动中被推倒后的恢复率。

### 对比起身效果

建议分别测试标准倒地、扩大扰动的倒地和左右偏斜俯卧。关闭推动，使用确定性
actor，按每次重置后的前 3.6 秒（180 个控制步）统计首次连续站稳 0.6 秒的比例。
仰卧和左右侧卧须先通过头部支撑和俯卧判据。同时记录片段结束时是否仍在行走，
以区分首次站稳与站稳后再次跌倒。

标准倒地可将 pitch 设为 ±90° 或 roll 设为 ±90°，初始关节扰动 ±0.04 rad。
扩大扰动时，前后倒地的 pitch 在标称值附近变化 ±25°，roll 在 ±30° 内变化。
侧卧的 roll 在标称值附近变化 ±25°，pitch 在 ±25° 内变化。
偏斜俯卧使用 `LEAN_POSES` 的左右镜像姿态，分别统计。

### 播放恢复策略

播放保留起点比例，四个方向均从标准倒地姿态开始，关闭额外姿态扰动和偏斜起点。

```bash
ckpt=$(ls -t logs/rsl_rl/microduck_amp_walk_recovery/*/model_*.pt | head -n 1)
uv run --extra cu128 play-microduck Mjlab-AMP-Flat-Microduck-Walk-Recovery \
  --checkpoint-file "$ckpt" --num-envs 8 --viewer native
```

部署时 ONNX 只包含 actor。外部控制程序需复现速度命令的暂停和恢复，
躯干高度来自仿真状态，没有加入 actor 输入。

在 [walk_env_cfgs.py](../src/mjlab/tasks/amp/config/microduck/walk_env_cfgs.py)
的 `microduck_walk_recovery_env_cfg` 中调整步行起身高度阈值和奖励门控，
用 `TUCK` 调整俯卧收腿目标角。Walk 和 Roller 共用的起点采样、翻身示范、
恢复奖励和课程升级条件在
[microduck_cfg.py](../src/mjlab/tasks/amp/mdp/recovery/microduck_cfg.py) 中设置。
探索和示范训练参数见 [rl_cfg.py](../src/mjlab/tasks/amp/config/microduck/rl_cfg.py)。

## 续训与 PPO 对照

续训前重新选择基础 Walk 检查点，以免沿用上一个起身示例的模型。
请使用默认站姿、特征顺序和历史长度与当前配置相同的 AMP checkpoint。
恢复内容包括 PPO、判别器、归一化统计与优化器。
经验回放池由新进程重新收集。`--agent.max-iterations 8000` 表示本次再训练 8000 轮。

```bash
ckpt=$(ls -t logs/rsl_rl/microduck_amp/*_walk_amp/model_*.pt | head -n 1)
uv run --extra cu128 train-microduck Mjlab-AMP-Flat-Microduck \
  --env.scene.num-envs 4096 --agent.seed 42 \
  --agent.resume True \
  --agent.load-checkpoint "$ckpt" \
  --agent.max-iterations 8000 \
  --agent.logger tensorboard --agent.run-name walk_amp_resume
```

同一环境的纯 PPO 对照可关闭 AMP，训练时也无需专家文件。
对照实验建议使用相同的种子、环境数量和迭代次数，单独保存日志。

```bash
uv run --extra cu128 train-microduck Mjlab-AMP-Flat-Microduck \
  --env.scene.num-envs 4096 --agent.seed 42 \
  --agent.algorithm.amp.enabled False \
  --agent.experiment-name microduck_ppo --agent.run-name walk_ppo \
  --agent.logger tensorboard
```

## 专家数据与时间窗口

文件需要包含 `fps`、`joint_names`、`body_names`、`joint_pos`、`joint_vel`
和世界系的 `body_pos_w`、`body_quat_w`（WXYZ）、`body_lin_vel_w`、
`body_ang_vel_w`。训练时按名称重排并检查帧率、形状及有限值。
每个片段首尾各忽略 0.04 秒，过滤异常速度，不跨文件拼接窗口。
示例实录 `walk_sim.npz` 共 8059 帧，在上述默认设置下得到 8053 个有效三帧窗口。
完整左右换脚周期约为 0.5 秒。每个窗口用中心附近最多 25 帧的机身系平均速度
做指令匹配，避免把直行中的左右摆动误当作侧移。
遇到片段边缘或被过滤的帧，平均范围在该侧截短。判别器仍读取连续 3 帧的原始特征。
调整 `command_window_frames` 时，两侧扩展帧数需相同。设为 3 可恢复原匹配方式。

## 调整速度指令与专家匹配

在 [walk_env_cfgs.py](../src/mjlab/tasks/amp/config/microduck/walk_env_cfgs.py)
中集中调整以下参数。每次修改后重新启动训练，匹配网格会使用本次实际指令范围。

| 函数 | 可调整的参数 |
| --- | --- |
| `microduck_velocity_command_cfg` | 三轴速度范围、重采样间隔、站立和单轴指令比例 |
| `microduck_amp_cfg` | 专家目录、各文件权重、速度过滤、匹配容差、候选数量、温度和奖励混合 |
| `microduck_flat_amp_env_cfg` | 历史长度、关键点、初始姿态和场景 |
| `_configure_training_randomization` | 物理参数、初始扰动、推动、噪声和延迟 |
| `_configure_rewards` | 前后与侧向跟踪宽度 `std`、`std_y`，站立与步态权重、足部阈值 |

匹配容差 `tolerance` 按 `(vx, vy, wz)` 排列。减小 `temperature` 会让采样更偏向
速度接近的窗口。权重设为 0 会排除对应文件。改变 `history_length` 后需重新训练判别器。
在 [rl_cfg.py](../src/mjlab/tasks/amp/config/microduck/rl_cfg.py) 设置
保存间隔 `save_interval=1000`、初始动作标准差 `init_std=0.5` 和
PPO 熵系数 `entropy_coef=0.003`。在 `microduck_amp_cfg` 中设置判别器学习率
`1e-5` 和每轮更新次数 `discriminator_updates=5`，PPO 仍每轮更新 20 次。
设为 `None` 时，判别器更新次数随 PPO 的 epoch 数与 minibatch 数的乘积变化。
完整 resume 会恢复已学到的探索标准差及判别器优化器里的学习率。
对比这些参数时，建议用相同 seed 和环境数从头训练。

### 独立控制两种采样

两个开关默认均为 `True`。可在训练命令末尾单独或同时追加下列参数。
下次启动时省略参数即可恢复配置文件中的设置。

| 实验 | 追加参数 |
| --- | --- |
| 关闭单轴速度指令采样 | `--env.commands.twist.enable-single-axis-sampling False` |
| 关闭专家速度匹配 | `--agent.algorithm.amp.sampler.conditional-sampling False` |

- `enable_single_axis_sampling=False` 取消纯前后、纯横移、原地转向和仅前进的
  专项采样。保留站立概率，默认 15% 站立，其余 85% 独立采样三轴速度。
  各专项比例仍保存在配置中，重新打开后生效。
- `conditional_sampling=False` 让 AMP 从全部有效专家窗口中按文件权重抽样。
  每个文件的权重均分给该文件的有效窗口。只有 `walk_sim.npz` 时，各窗口等概率。
  此时跳过速度网格、容差筛选、最近邻和温度加权，保留判别器、奖励混合、
  专家数据过滤和策略窗口有效性检查。`AMP/matched_fraction` 恒为 1，
  可用 `AMP/ready_fraction` 查看满足历史要求的策略窗口比例。

### 其他消融参数

| 实验 | 追加参数 |
| --- | --- |
| 只用逐帧跟踪奖励 | `--env.rewards.track-linear-velocity.params.instant-weight 1.0 --env.rewards.track-angular-velocity.params.instant-weight 1.0` |
| 关闭短摆动惩罚 | `--env.rewards.short-swing-landings.weight 0` |
| 恢复三帧速度匹配 | `--agent.algorithm.amp.dataset.command-window-frames 3` |
| 取消专门采样原地转向 | `--env.commands.twist.rel-yaw-envs 0` |
| 仅取消纯横移专项采样 | `--env.commands.twist.rel-lateral-envs 0` |
| 将风格混合系数改为 0.3 | `--agent.algorithm.amp.task-weight 0.7` |
| 恢复每轮 20 次判别器更新 | `--agent.algorithm.amp.discriminator-updates 20` |
| 关闭横移指令 | `--env.commands.twist.ranges.lin-vel-y '(0.0,0.0)'` |
| 收紧侧向匹配容差 | `--agent.algorithm.amp.sampler.tolerance '(0.075,0.03,0.35)'` |

## 训练随机化

AMP 在自己的 [walk_env_cfgs.py](../src/mjlab/tasks/amp/config/microduck/walk_env_cfgs.py)
中通过 `_configure_training_randomization` 设置随机化参数。
IMU 安装误差、重力投影和 BAM 摩擦采样由 AMP 的
[randomization_microduck.py](../src/mjlab/tasks/amp/mdp/randomization_microduck.py)
实现。调整这些设置只影响 AMP。AMP 围绕默认站姿重置，初始偏航范围为 ±0.5 rad。

| 采样时机 | 随机化范围 |
| --- | --- |
| 启动时 | 躯干质量与惯量同步缩放 0.9～1.1 倍，足底摩擦系数 0.3～0.9 |
| 启动时 | 编码器偏置 ±0.015 rad，IMU 安装角误差 0～6° |
| 启动时 | 每台机器人独立采样供电 7.4～8.0 V、压降增益 0～0.2 V/(N·m)，跨回合保持 |
| 每个物理步 | 14 个舵机共享 3～6 步指令延迟（15～30 ms），按上一步总负载计算压降，最低 7.0 V |
| 每次重置 | 躯干与头部各轴质心偏移 ±3 mm，转子惯量和 BAM 非黏性摩擦各缩放 0.9～1.1 倍 |
| 每次重置 | 根部 X/Y ±2 cm、Z 0～2 cm、roll/pitch 各 ±0.3 rad、yaw ±0.5 rad，舵机角各 ±0.04 rad |
| 重置时及每 6～8 秒推动 | 线速度增量 X/Y ±0.3、Z ±0.1 m/s，角速度增量 roll/pitch ±0.52、yaw ±0.78 rad/s |

初始速度和外部推动各自采样，可独立调整。AMP actor 的陀螺仪和重力投影使用
同一个 IMU 安装旋转。角速度、重力投影和关节速度分别每 64 个控制步
重采样 0 或 1 步观测延迟（0 或 20 ms）。角速度、重力投影、关节角、关节速度
分别叠加幅值为 0.03、0.01、0.001、0.25 的均匀噪声。
观测噪声和观测延迟只作用于 actor。舵机指令延迟和供电变化会影响实际仿真运动，
critic 和判别器读取相应的真实仿真状态。
AMP 播放使用默认站姿和标称物理参数，关闭上述扰动。

## Microduck 步态奖励

在 `_configure_rewards` 中调整以下各项。存活、终止、关节限位等通用项沿用
[amp_env_cfg.py](../src/mjlab/tasks/amp/amp_env_cfg.py)。权重作用于每步原始项，
随后由环境按 0.02 秒积分，再与 AMP 风格奖励混合。机身系速度误差为实测值减指令值。
前后、侧向的误差宽度分别为 0.06、0.04 m/s，偏航角速度宽度为 0.24 rad/s。

```text
linear(Δv)  = 3.0 × exp(−(Δvx / 0.06)² − (Δvy / 0.04)²)
angular(Δw) = 2.5 × exp(−(Δwz / 0.24)²)
移动时每项得分 = 0.95 × f(最近 25 步的有符号误差均值) + 0.05 × f(当前误差)
三轴指令全为零时每项得分 = f(当前误差)
```

这里的 `f` 分别取 `linear` 和 `angular`。速度先平均再代入指数函数，允许每一步内
交替加速和减速。`STRIDE_STEPS=25` 对应 0.5 秒，同时设置专家匹配和跟踪奖励窗口。
奖励使用当前及过去的速度，`instant_weight=0.05` 保留即时响应。
每个环境重置或任一指令分量改变时独立清空历史，窗口未满时仅平均已有样本。

| 奖励项 | 权重 | 计算方式 |
| --- | ---: | --- |
| `leg_trunk_contact` | −0.8 | 腿段与躯干接触力超过 0.5 N 的腿段与子步组合占比 |
| `joint_torques_l2` | −0.02 | 14 个直通电机的实际输出扭矩平方和，静止顶住时也计罚 |
| `action_rate_l2` | −0.002 | 相邻控制步原始动作之差的平方和 |
| `joint_vel_l2` | −0.00002 | 14 个关节的角速度平方和 |
| `stand_still_joint_deviation_l1` | −0.1 | 站立指令下，各关节偏离默认姿态的绝对值之和 |
| `feet_slide` | −0.1 | 支撑脚足底标记点的世界系水平速率之和 |
| `swing_feet_clearance` | −0.2 | 摆动脚离地不足 5 mm 时，按高度缺口和相对机身的水平速率计罚 |
| `feet_air_time_positive_biped` | +3.0 | 单脚支撑时取触地时长与另一脚腾空时长的较小值，最多 0.20 秒 |
| `short_swing_landings` | −0.8 | 每只脚落地时计一次 `max(0, 1 − 腾空秒数 / 0.14)`，没有腾空历史时跳过 |

腿身接触传感器只检查左右大腿和小腿与 `trunk_base` 的接触，每个物理子步
取各腿段最大的接触力。一个控制步共检查 4 个腿段 × 4 个子步。
单个腿段只在一个子步超过阈值时，积分前扣 0.05。两条小腿持续顶住时扣 0.4。
这些奖励不会裁剪动作或位置目标。做消融可分别设置
`--env.rewards.leg-trunk-contact.weight 0` 和 `--env.rewards.joint-torques-l2.weight 0`。

站立要求平移指令模长小于 0.01 m/s，且偏航指令绝对值小于 0.1 rad/s。
平移指令模长大于 0.01 m/s，或偏航指令绝对值大于 0.1 rad/s 时，
横移、倒退和原地转向均可获得单脚支撑奖励。双脚触地或双脚腾空时该项为零。

打滑和离地高度使用 `left_foot`、`right_foot` 标记点。最近 3 个物理步中
任一步的足部净接触力模长超过 1 N，该脚按接触处理。摆动脚相对机身的
水平速率在 0.10～0.20 m/s 间线性增加惩罚，达到 0.20 m/s 时按全部缺口计罚。
单脚支撑时长独立使用接触传感器逐物理步记录的接触和腾空时间。
落地惩罚使用上一次腾空时长，扣除检测到落地的一个物理步。
例如腾空 70 ms 后落地，单脚扣分为 `0.8 × 0.5 × 0.02 = 0.008`。
达到 140 ms 后继续延长腾空不会从这一项获得额外奖励。

消融时可单独追加 `--env.rewards.feet-air-time-positive-biped.weight 0`。
建议固定随机种子和训练步数，分别对比侧向速度误差、站立漂移以及支撑脚打滑。
日志 `Episode_Metrics/vx_mae`、`vy_mae` 和 `yaw_rate_mae` 对每一步的绝对误差
按实际回合长度取平均。旧的 `Metrics/twist/error_vel_*` 用最长指令时长归一化，
改变重采样周期后数值不能直接横比。建议用相同指令分别从站立和前进状态测试起步。
`vx_window_mae`、`vy_window_mae`、`yaw_rate_window_mae` 先对有符号误差做滑动平均，
再取绝对值。`landings_per_s` 统计控制步末仍触地的双脚新落地事件，包含站立时段。
评价步态时，用相同速度指令同时检查平均速度、落脚次数、横滚幅度与打滑。
落脚次数降低也可能来自不起步或拖脚。

## 训练参数与策略接口

- 物理步长 5 ms，每 4 步更新一次动作，即 50 Hz。训练回合上限 20 秒。
  基座高度低于 0.08 m 或倾角超过 70° 时重置。
- 训练每 5～8 秒重新采样指令，15% 为站立。非站立指令中，20% 只采样前后速度，
  25% 只采样侧向速度，15% 只采样原地转向，其余 40% 独立采样三个分量。
  单轴指令保留原速度范围和正负号，
  其余两轴为零。前后范围为 −0.15～0.20 m/s，侧向为 ±0.10 m/s，偏航为 ±1.0 rad/s。
  播放沿用 5～8 秒重采样，10% 站立，其余为三轴混合指令。
- 默认站姿取自 `walk_sim.npz` 首尾的静止段并做左右对称化。初始根高度为 0.119 m。
  左右髋 roll 分别为 −0.09、+0.09 rad，双腿髋 pitch、膝、踝依次为
  −0.45、−0.01、0.455 rad，颈和头 pitch 分别为 −0.135、0.41 rad，其余为零。
  14 个 HD1910 舵机使用固件增益 `kp_fw=5.0`，位置目标为
  `default_joint_pos + 0.25 × action`（rad）。动作按左腿 5、颈头 4、右腿 5 排列。
  以 ONNX 中的 `joint_names`、`default_joint_pos` 和 `action_scale` 为准。
- ONNX 仅导出带观测归一化的 actor。输入形状为 `[1, 51]`，输出为 `[1, 14]`。
  训练的 critic 有 62 维，额外使用机身线速度、双脚接触标志和接触力。

| Actor 列，左闭右开 | 内容 | 单位 |
| --- | --- | --- |
| 0～3 | 机身角速度 | rad/s |
| 3～6 | 机身系重力方向 | 无量纲 |
| 6～20 | 关节角减默认角 | rad |
| 20～34 | 关节速度，训练模拟 0 或 1 帧延迟 | rad/s |
| 34～48 | 上次原始 action | 无量纲 |
| 48～51 | 前向、侧向速度和偏航角速度指令 | m/s、m/s、rad/s |

判别器按时间顺序读取 3 帧，每帧 49 维。包括去偏航的 6 维姿态、机身角速度、
绝对关节角、关节速度，以及双踝和双髋相对基座的机身系位置。
开启条件采样时，速度指令用于挑选匹配的专家样本，判别器只看运动特征。
各轴匹配容差为 0.075 m/s、0.045 m/s、0.35 rad/s，网格间距为容差的四分之一。
每个网格最多从最近的 256 个有效窗口中按速度距离和文件权重抽样。
采样温度为 0.15。每个文件的权重均分给其窗口，默认 `walk_sim` 权重为 1.0。
未列出的文件也会按 1.0 参与采样。站立指令的采样比例单独设置。

判别器以专家 +1、策略 −1 为目标，使用最小二乘损失和专家输入梯度惩罚。
有效窗口的训练奖励为

```text
style = max(0, 1 - 0.25 × (D - 1)²)
reward = 0.6 × task_reward + 0.4 × 5.0 × 0.02 × style
```

环境已对任务奖励按时间步积分。`task_weight=0.6` 决定混合系数，
`style_scale=5.0` 决定风格奖励幅度。每个有效步的风格贡献上限为 0.04，
实际占总奖励的比例随任务得分和判别器输出变化。
速度网格内没有候选专家或指令超出网格时，有效策略窗口仍进入回放池并按原比例混合
风格奖励。判别器每次抽到这些窗口时，按文件权重从全部有效专家窗口中重新随机抽样，
与关闭条件采样时的分布一致。同批次中能匹配的窗口继续使用速度匹配。
跨重置、跨指令、终止或历史不足的窗口只使用原任务奖励，也不会进入判别器回放池。
日志中 `Mean reward` 统计环境原始回报，`AMP/mixed_reward` 为送入 PPO 的每步平均奖励。
`AMP/ready_fraction` 反映有效历史占比，`AMP/matched_fraction` 反映指令网格
有候选专家的比例。`AMP/fallback_fraction` 表示全部环境步中历史有效且需要回退的比例。
关闭条件采样时该值为 0。评估时还应比较速度误差、摔倒频率和实际步态。

## 步行任务代码索引

| 路径（相对 `src/mjlab/tasks/amp/`） | 职责 |
| --- | --- |
| `amp_env_cfg.py` | 直接组装 AMP 的平地场景、观测、事件、奖励与终止条件 |
| `mdp/` | 速度指令、专家与仿真共用的特征变换、指令历史、传感器随机化和奖励 |
| `motion/` | 命名 NPZ 读取、片段过滤与速度匹配 |
| `rl/` | AMP 参数、PPO 扩展、判别器、回放池和导出 |
| `config/microduck/` | Walk 和 Roller 各自的环境配置、采样权重与任务注册 |

AMP 的环境、指令、奖励和导出逻辑均放在 `tasks/amp/` 下。机器人资产和执行器由框架提供。
如果要注册独立的步行实验，见[任务注册与 RSL-RL 配置](source/training/rsl_rl.rst)。
轮滑任务对传感器、接触奖励和判别器的修改见[轮滑指南](microduck_amp_roller.md)。
