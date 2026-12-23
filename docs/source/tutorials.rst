.. _tutorials:

第一次训练与项目结构
==========================

完成 :doc:`installation` 后，从仓库根目录运行下面的命令。
如果选择了其他依赖组，记得替换 ``cu128``。

先跑通两个迭代
--------------

步行 AMP 使用仓库内的专家数据，可以直接启动。采用本地 TensorBoard 日志，
不需要配置 W&B 账号。

.. code-block:: bash

   uv run --extra cu128 train-microduck Mjlab-AMP-Flat-Microduck \
     --env.scene.num-envs 64 --agent.max-iterations 2 \
     --agent.logger tensorboard --agent.seed 42 --agent.run-name walk_smoke

查看启动时打印的日志目录。正常结束后，下列命令列出最近一次试跑的结果，
并按迭代编号选择最后一个模型。

.. code-block:: bash

   run=$(ls -d logs/rsl_rl/microduck_amp/*_walk_smoke | tail -n 1)
   ls "$run"
   pt=$(ls -v "$run"/model_*.pt | tail -n 1)
   uv run --extra cu128 play-microduck Mjlab-AMP-Flat-Microduck \
     --checkpoint-file "$pt" --num-envs 1 --viewer viser

首次试跑的目的是确认能加载数据、计算奖励、保存模型并播放。两轮训练后的
策略仍可能摔倒。要开始完整训练，可把环境数改为 4096，去掉
``--agent.max-iterations 2`` 并换一个运行名。显存不足时降低环境数。

选择下一步
----------

- 要按速度指令行走或起身，见 :doc:`../microduck_amp`。
- 要训练葫芦步或轮滑起身，见 :doc:`../microduck_amp_roller`。
- 要复现指定片段并计算误差，见 :doc:`training/motion_imitation`。
- 要续训、录像、导出场景或检查异常，见 :doc:`../microduck_cli`。

从文件定位配置
--------------

项目根目录的 ``pyproject.toml`` 列出可执行命令。``motions/tracking/microduck/``
存放输入数据，``logs/rsl_rl/`` 存放本地结果，``sim2sim/microduck/`` 是独立仿真包。
核心代码在 ``src/mjlab/``，下表路径均相对于这个目录。

.. list-table::
   :header-rows: 1
   :widths: 37 63

   * - 修改目标
     - 文件及作用
   * - 模型、碰撞和关节顺序
     - ``asset_zoo/robots/microduck/__init__.py`` 指定 14 个舵机和加载的
       MJCF。默认选 ``mjcf/robot_walk.xml``，轮滑选 ``mjcf/robot_rollers.xml``。
   * - 电机和摩擦
     - ``actuator/servo_bam/Feetech/`` 中的 ``actuator.py`` 接入仿真，
       ``model.py`` 计算力矩和摩擦，``params/m6.json`` 提供辨识参数。
   * - 步行速度范围、观测、奖励和随机化
     - ``tasks/amp/config/microduck/walk_env_cfgs.py``。
       轮滑专用设置在同目录的 ``roller_env_cfgs.py``。
   * - 专家数据与风格奖励
     - ``tasks/amp/motion/`` 读取 NPZ、过滤窗口和匹配速度。
       ``tasks/amp/rl/`` 实现判别器、回放和 AMP 更新。
   * - 起身训练
     - ``tasks/amp/mdp/recovery/`` 处理重置、状态切换、奖励和课程。
       ``tasks/amp/rl/recovery_demo.py`` 负责采集和拟合示范。
   * - 参考动作和跟踪误差
     - ``tasks/tracking/config/microduck/env_cfgs.py`` 定义锚点、观测和终止条件。
       ``tasks/tracking/mdp/`` 实现动作指令与误差计算。
   * - PPO 参数、任务名与实验目录
     - ``tasks/amp/config/microduck/`` 与 ``tasks/tracking/config/microduck/``
       各有 ``rl_cfg.py`` 和注册用的 ``__init__.py``。见 :doc:`training/rsl_rl`。
   * - 命令行和查看器
     - ``scripts/microduck/`` 提供专用入口。``scripts/train.py`` 和
       ``scripts/play.py`` 负责启动，``viewer/microduck/`` 设置相机和渲染。
   * - 自动导出 ONNX
     - 两个任务各自的 ``rl/runner.py`` 负责导出，``rl/runner_microduck.py``
       写入舵机参数、关节顺序与默认角。

训练环境按任务 ID 装配。调参前先检查运行目录中的 ``params/env.yaml``
和 ``params/agent.yaml``，它们包含启动时实际使用的配置。一次性对比实验
可直接用命令行覆盖参数，长期使用的默认值再写回对应任务配置。
