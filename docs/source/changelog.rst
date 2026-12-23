Microduck-RL 更新记录
==========================

Upcoming version (not yet released)
-----------------------------------

Added
^^^^^

- 提供 Microduck 步行和轮滑两种模型、14 个 Feetech HD1910 BAM 舵机及轮滑版的
  4 个被动轮。
- 提供 4 个 AMP 任务，支持步行、轮滑葫芦步及相应的倒地恢复训练。
- 提供 4 个 Tracking 任务、50 Hz 参考动作、CSV 转换工具和跟踪误差评估。
- 支持从本地检查点续训、自动导出 ONNX，以及使用原生 MuJoCo 和 ONNX Runtime
  独立运行轮滑 AMP 和轮滑起身策略。
- 提供中文安装、训练和命令行指南。详见 :doc:`installation` 和
  :doc:`../microduck_cli`。
- 在 README 顶部添加 Microduck 的 Frost Rush 圣诞封面图。

Changed
^^^^^^^

- 独立仿真通过 ``--policy`` 加载用户导出的 ONNX，仓库不再附带预训练权重。
- 以 ``microduck-rl`` 作为发行包名称，保留 ``mjlab`` 导入路径及训练命令。
