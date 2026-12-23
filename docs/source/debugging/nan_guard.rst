.. _nan-guard:

NaN 检测与回放
======================

如果仿真异常、关节速度突变或训练出现非有限数值，可用 NaN Guard 记录出错前的
仿真状态。先用较小的环境数复现，记录检查点、任务、种子和动作文件。

.. code-block:: bash

   uv run --extra cu128 train-microduck Mjlab-AMP-Flat-Microduck \
     --env.scene.num-envs 64 --agent.logger tensorboard --enable-nan-guard True

回放异常
--------

检测到 NaN 或 Inf 后，在终端打印的目录中查找转储。默认目录是
``/tmp/mjlab/nan_dumps/``。只有生成转储后才可以执行下列命令。

.. code-block:: bash

   uv run --extra cu128 viz-nan-microduck /tmp/mjlab/nan_dumps/nan_dump_latest.npz

网页查看器提供步数和环境选择控件。先查看异常之前的接触与姿态，再比较其他
出错环境。需要异地复查时，复制同一时间戳的两个文件。

- ``nan_dump_<时间戳>.npz`` 保存按步编号的 ``states_step_NNNNNN``
  状态数组与 ``_metadata``。元数据包含异常环境编号和配套的模型文件名。
- ``model_<时间戳>.mjb`` 是回放用的二进制 MuJoCo 模型，需与 NPZ 同目录。
- ``nan_dump_latest.npz`` 和 ``model_latest.mjb`` 是指向最新文件的符号链接。

.. figure:: ../_static/content/nan_debug.gif
   :alt: mjlab NaN 回放查看器

   框架的异常状态回放界面。

采样与配置
----------

每步计算前缓存关节位置、速度以及模型存在的激活与动捕状态。计算后检查
``qpos``、``qvel``、``qacc``、``qacc_warmstart`` 和 ``sensordata``。
每个检测器只在首次发现异常时写入文件。默认保留最近 100 步，缓存覆盖所有环境，
落盘时最多选取前 5 个异常环境。可在构建环境前调整 ``cfg.sim.nan_guard``。

.. code-block:: python

   from mjlab.utils.nan_guard import NanGuardCfg

   cfg.sim.nan_guard = NanGuardCfg(
     enabled=True,
     buffer_size=100,
     output_dir="/tmp/mjlab/nan_dumps",
     max_envs_to_dump=5,
   )

异常回合终止
------------

在排查期间若需要让出错环境提前重置，可在任务工厂中增加终止项。

.. code-block:: python

   from mjlab.envs.mdp.terminations import nan_detection
   from mjlab.managers.termination_manager import TerminationTermCfg

   cfg.terminations["nan_term"] = TerminationTermCfg(func=nan_detection)

查看 ``Episode_Termination/nan_term`` 的触发频率。如果只在某类接触、摔倒或
翻身时集中触发，重置会减少策略学习这些动作的机会。请保留转储并定位异常来源。
