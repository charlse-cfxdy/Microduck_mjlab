.. _rsl_rl:

任务注册与 RSL-RL 配置
================================

从任务 ID 查看实际配置
----------------------

``import mjlab.tasks`` 会导入任务配置包。每个包在 ``__init__.py`` 中调用
``register_mjlab_task``，将一个唯一 ID 关联到训练环境、播放环境、
RSL-RL 配置和训练器类。可以直接查询注册表核对默认值，无需启动仿真。

.. code-block:: bash

   uv run --extra cu128 python - <<'PY'
   from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg

   for task in list_tasks():
       env = load_env_cfg(task)
       agent = load_rl_cfg(task)
       print(task, agent.experiment_name, env.scene.num_envs, agent.max_iterations)
   PY

四列依次是任务 ID、实验目录、每张卡的默认环境数和默认训练轮数。
训练时明确传入 ``--env.scene.num-envs``，播放时使用 ``--num-envs``。
完整运行示例见 :doc:`../../microduck_cli`。

内置任务如何组成
----------------

- ``src/mjlab/tasks/amp/config/microduck/__init__.py`` 注册 4 个 AMP 任务。
  基础 ID 是 ``Mjlab-AMP-Flat-Microduck``。步行起身加
  ``-Walk-Recovery``，葫芦步加 ``-Roller``，轮滑起身加
  ``-Roller-Recovery``。
- ``src/mjlab/tasks/tracking/config/microduck/__init__.py`` 注册 4 个
  Tracking 任务。基础 ID 是 ``Mjlab-Tracking-Flat-Microduck``。
  轮滑版加 ``-Roller``，两种模型都可在末尾加 ``-No-State-Estimation``。
- ``src/mjlab/tasks/registry.py`` 按 ID 保存配置。重复注册会报错。
  ``load_env_cfg`` 和 ``load_rl_cfg`` 返回深拷贝，修改副本只影响当前运行。

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - 注册参数
     - 用途
   * - ``env_cfg``
     - 训练场景、动作、观测、奖励、事件、终止条件和课程。
   * - ``play_env_cfg``
     - ``load_env_cfg(task, play=True)`` 选择的播放配置。
       定量评估使用训练配置，并在评估脚本中调整采样和扰动。
   * - ``rl_cfg``
     - 网络结构、PPO 超参数、采样步数、日志目录和保存间隔。
       AMP 还包含专家采样器和判别器配置。
   * - ``runner_cls``
     - 任务训练器。Microduck 训练器负责导出舵机参数，起身训练器还保存课程进度。

注册一个步行实验
----------------

如果只是试一次新参数，可用命令行覆盖。需要长期保留一个可单独选择的实验时，
可以在 AMP 的 ``config/microduck/__init__.py`` 末尾加入下面的示例。
示例复用本文件已导入的工厂和训练器，单独设置实验目录和 PPO 熵系数。

.. code-block:: python

   walk_rl = microduck_amp_ppo_runner_cfg()
   walk_rl.experiment_name = "microduck_amp_walk_variant"
   walk_rl.algorithm.entropy_coef = 0.002

   register_mjlab_task(
     task_id="Mjlab-AMP-Flat-Microduck-Walk-Variant",
     env_cfg=microduck_flat_amp_env_cfg(),
     play_env_cfg=microduck_flat_amp_env_cfg(play=True),
     rl_cfg=walk_rl,
     runner_cls=MicroduckAmpRunner,
   )

保留 ``Mjlab-AMP-Flat-Microduck`` 或 ``Mjlab-Tracking-Flat-Microduck``
前缀，专用训练和播放入口按这两个前缀筛选任务。
重新启动 CLI 后，用下列命令检查新任务及覆盖的参数。

.. code-block:: bash

   uv run --extra cu128 list-envs-microduck
   uv run --extra cu128 train-microduck Mjlab-AMP-Flat-Microduck-Walk-Variant \
     --help | grep -A 2 entropy-coef

如果改变观测顺序、控制关节或动作缩放，请同时核对训练和播放工厂、旧检查点
兼容性以及 ONNX 的消费程序。实验名只负责区分文件，无法保证模型接口兼容。

训练器如何工作
--------------

``scripts/train.py`` 使用注册配置创建 ``ManagerBasedRlEnv``，
随后由 ``RslRlVecEnvWrapper`` 初始化环境、把观测打包为 ``TensorDict``、
合并终止与截断标志并保留超时信息。设置 ``clip_actions`` 时包装器还会裁剪动作。

默认每个环境每轮采样 24 步。PPO 根据回报更新 actor 和 critic。
AMP 还使用专家窗口与策略回放样本训练判别器，并把风格项加入任务奖励。
Tracking 在每个控制步提供参考动作。两者的观测与导出接口不同。

训练脚本在运行目录的 ``params/`` 保存实际启动参数。保存检查点时，
对应的训练器还会尝试更新 ONNX。恢复训练时，``--agent.max-iterations``
指定本次要执行的迭代数。多卡采样规则见 :ref:`distributed-training`，
注册表函数见 :doc:`../api/tasks`。

引用
----

.. code-block:: bibtex

   @article{schwarke2025rslrl,
       title={RSL-RL: A Learning Library for Robotics Research},
       author={Schwarke, Clemens and Mittal, Mayank and Rudin, Nikita and
               Hoeller, David and Hutter, Marco},
       journal={arXiv preprint arXiv:2509.10771},
       year={2025}
   }
