# 在 mjlab 中使用 HD1910

## 本仓库中的 Microduck

`get_microduck_robot_cfg()` 为步行版的 14 个主动关节配置 HD1910。传入
`rollers=True` 可切换到滚轮版，四个滚轮关节保持被动。两版均使用 `m6` 辨识参数、
7.4 V 标称供电和 `kp_fw=5.0`。MJCF 中的 `<motor>` 接收 BAM 算出的力矩，位置目标由
mjlab 的 `JointPositionActionCfg` 传给 BAM。

Microduck 的 Tracking 和 AMP 训练分别在各自的 `_configure_training_randomization`
里设置供电和指令延迟。每个环境在启动时独立采样电压 7.4～8.0 V 和压降增益
0～0.2 V/(N·m)，跨回合保持。14 个舵机共用电源，按上一物理步各电机力矩绝对值
之和计算压降，有效电压为 `max(7.0, vin - gain × sum(abs(torque_prev)))`。
每个物理步为每台机器人采样 3～6 步指令延迟（15～30 ms），舵机位置和速度反馈
使用当前值。重置后清空该机器人的负载记录，首条位置指令填充延迟队列。

播放保持 7.4 V，关闭压降和指令延迟。ONNX 的 `vin` 和 `kp_fw` 记录标称电压和
固件增益。实机舵机的固件增益需要单独设置。

```python
from mjlab.actuator.servo_bam.Feetech import bam_init
from mjlab.asset_zoo.robots import MICRODUCK_ACTUATED_JOINTS, get_microduck_robot_cfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg

env_cfg.scene.entities["robot"] = get_microduck_robot_cfg()
env_cfg.actions["joint_pos"] = JointPositionActionCfg(
  entity_name="robot",
  actuator_names=MICRODUCK_ACTUATED_JOINTS,
  scale=0.25,
)
env_cfg.events["bam_init"] = EventTermCfg(func=bam_init, mode="startup")
```

步行版的 XML 自带地面，滚轮版可使用任务的场景地面。

## 调整训练设置

- [模型工厂](../../../asset_zoo/robots/microduck/__init__.py) 显式将
  `kp_fw` 设为 5.0。单独创建 `HD1910ActuatorCfg` 时，类默认值为 32.0。
- [步行 AMP](../../../tasks/amp/config/microduck/walk_env_cfgs.py)、
  [轮滑 AMP](../../../tasks/amp/config/microduck/roller_env_cfgs.py) 和
  [动作跟踪](../../../tasks/tracking/config/microduck/env_cfgs.py)
  分别设置训练时的扰动。修改后检查本次运行的 `params/env.yaml`。
- [独立仿真包](../../../../../sim2sim/microduck/README.md) 使用自己的
  `bam.py` 和 `assets/m6.json`。变更辨识参数后，需同步检查仿真包中的副本。

## 替换理想执行器

在构建环境之前，用 `HD1910ActuatorCfg` 替换机器人 `articulation.actuators` 中对应的执行器配置。以下示例替换 `robot` 的全部执行器，将关节名改成 MJCF 中的实际名称。

```python
from dataclasses import replace

from mjlab.actuator.servo_bam.Feetech import HD1910ActuatorCfg, bam_init
from mjlab.asset_zoo.robots import MICRODUCK_ACTUATED_JOINTS
from mjlab.managers.event_manager import EventTermCfg

robot_cfg = env_cfg.scene.entities["robot"]
articulation = robot_cfg.articulation
assert articulation is not None

hd1910_cfg = HD1910ActuatorCfg(
  target_names_expr=MICRODUCK_ACTUATED_JOINTS,
  model="m6",
  vin=7.4,
  kp_fw=5.0,
)
env_cfg.scene.entities["robot"] = replace(
  robot_cfg,
  articulation=replace(articulation, actuators=(hd1910_cfg,)),
)
env_cfg.events["bam_init"] = EventTermCfg(func=bam_init, mode="startup")
```

- 只替换部分关节时，把其他关节的执行器配置留在 `actuators` 元组里。每个 HD1910 关节只由一个配置负责。
- 沿用任务中为这些关节发送目标角度的 `JointPositionActionCfg`。目标角度以弧度计，`kp_fw` 是舵机固件 P 增益，原理想 PD 的 `stiffness`、`damping`、`effort_limit` 各有不同含义。
- `bam_init` 让 mjlab 为每个并行环境分配独立的摩擦数据。如果你直接用 `Scene` 和 `Simulation`，在首次计算执行器输出前调用 `sim.expand_model_fields(("dof_frictionloss", "dof_damping"))`。
- 如果目标任务的 `pd_gains` 域随机化覆盖旧执行器，需要将该事件限定到其余内置执行器，或改成自定义事件，通过 HD1910 实例的 `set_gains(env_ids, kp_scale=..., kd_scale=...)` 调整增益。缩放系数形状为 `(len(env_ids), 1)`，同组关节共享一组系数。`kd_scale` 缩放反电动势产生的阻尼。

## 参数与依赖

- `params/m1.json` 到 `params/m6.json` 来自本项目 HD1910（7.4 V）的辨识结果，默认使用 `m6`。参数会按模块所在目录加载。若目标项目打包成 wheel，将 `mjlab/actuator/servo_bam/Feetech/params/*.json` 一起纳入包数据。
- `model.py` 负责电压控制、电机力矩和摩擦计算。`actuator.py` 将它们接入 mjlab 的关节位置目标和 MuJoCo Warp 的摩擦求解。关节转动惯量、干摩擦和黏性阻尼均使用拟合参数。
- 台架参数 `q_offset`、`command_delay` 用于实验回放。训练中的关节零位由机器人模型与动作配置定义，命令延迟用 mjlab 的 `delay_min_lag`、`delay_max_lag` 设置，单位为物理步。
- `vin_drop_gain_range` 按电机力矩估算压降，`vin_drop_resistance_range` 按电池内阻（Ω）与估算电流计算压降。两者只能启用一种，`vin_min` 设置压降后的电压下限。
- 依赖目标项目的 PyTorch、NumPy 和 mjlab 仿真栈。原始适配版本为 mjlab 1.3.x、MuJoCo 3.7.x、MuJoCo Warp 3.7.x 和 Warp 1.12.x。

代码源自 BAM，按 Apache 2.0 许可证分发。复制时一并保留 [LICENSE](LICENSE)。
