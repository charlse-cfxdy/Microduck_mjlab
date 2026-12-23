Microduck 训练手册
==========================

这里介绍如何用 mjlab 训练 Microduck 步行、轮滑、跌倒恢复和动作跟踪。
步行与轮滑共用 14 个 HD1910 舵机，轮滑版额外模拟 4 个被动轮。
策略以 50 Hz 更新，MuJoCo 每个控制周期计算 4 个物理步。

从目标选择任务
--------------

- **按速度指令运动**。先看 :doc:`microduck_amp` 或
  :doc:`microduck_amp_roller`。AMP 从专家动作中学习步态，部署只需观测和速度指令。
- **跌倒后继续运动**。从相同步态的模型开始训练对应的 Recovery 任务。
  两篇 AMP 指南都包含起身训练和课程指标。
- **按指定动作运动**。在 :doc:`source/training/motion_imitation` 中选择步行或轮滑
  Tracking，使用同一份 NPZ 训练、播放并计算跟踪误差。
- **验证轮滑策略**。按 :doc:`source/installation` 中的独立仿真步骤加载自己导出的
  轮滑 AMP 或轮滑起身 ONNX，支持无窗口 CPU 测试。

第一次使用可按顺序完成 :doc:`source/installation` 和 :doc:`source/tutorials`。
命令行参数、日志和续训示例集中在 :doc:`microduck_cli`。

.. toctree::
   :maxdepth: 1
   :caption: 快速开始

   source/installation
   source/tutorials
   microduck_cli
   source/training/rsl_rl
   source/faq

.. toctree::
   :maxdepth: 1
   :caption: Microduck 训练指南

   microduck_amp
   microduck_amp_roller
   source/training/motion_imitation
   source/viewers
   source/debugging/export_scene
   source/debugging/nan_guard
   source/training/distributed_training
   source/training/cloud

.. toctree::
   :maxdepth: 1
   :caption: mjlab 框架参考

   source/architecture_overview
   source/entity/index
   source/actuators
   source/sensors/index
   source/scene
   source/terrain

.. toctree::
   :maxdepth: 1
   :caption: 环境与管理器

   source/environment_config
   source/observations
   source/actions
   source/rewards
   source/terminations
   source/commands
   source/events
   source/randomization
   source/curriculum
   source/metrics
   source/recorders

.. toctree::
   :maxdepth: 2
   :caption: API 参考

   source/api/index

.. toctree::
   :maxdepth: 1
   :caption: 开发与背景资料

   source/contributing
   source/changelog
   source/motivation
   source/migration_isaac_lab
   source/research

许可与引用
----------

本项目基于 `mjlab <https://github.com/mujocolab/mjlab>`_，
沿用 Apache 2.0 许可。完整条款与框架引用见仓库根目录的
``LICENSE`` 和 ``CITATION.cff``。感谢 Isaac Lab、MuJoCo Warp、RSL-RL
和 BAM 项目提供的设计和实现。
