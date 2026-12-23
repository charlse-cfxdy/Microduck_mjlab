.. _faq:

常见问题与故障排查
==========================

Microduck 训练
--------------

找不到命令或注册任务
~~~~~~~~~~~~~~~~~~~~~~~~

在根目录运行 ``uv run --extra cu128 list-envs-microduck``，应该看到
4 个 AMP 和 4 个 Tracking 任务。如果只安装了上游发行包，请按
:doc:`installation` 在本仓库源码目录同步环境。
训练参数放在任务名之后，用 ``train-microduck 任务ID --help`` 查看完整选项。

提示缺少动作文件
~~~~~~~~~~~~~~~~

检查运行目录和文件扩展名。步行 AMP 默认读取
``motions/tracking/microduck/npz/loco_50fps/``，轮滑 AMP 和起身任务共用
``roller_50fps/roller_skating.npz``。Tracking 训练传
``--env.commands.motion.motion-file``，本地播放和评估传 ``--motion-file``。
轮滑动作带有额外的轮轴状态，用步行模型加载会报错。
转换自己的数据见 :doc:`training/motion_imitation`。

模型的输入维度不匹配
~~~~~~~~~~~~~~~~~~~~

先核对运行目录的 ``params/agent.yaml`` 和 ``params/env.yaml``。
AMP、Tracking 和 Tracking No-State 的 actor 输入分别为 51、85、79 维。
即使维度相同，步行和轮滑的默认站姿与接触模型也不同。
续训用 ``.pt``，独立轮滑仿真通过 ``--policy`` 加载轮滑 AMP 或起身任务导出的 ONNX。
见 :doc:`../microduck_cli`。

训练时显存不足或看起来卡住
~~~~~~~~~~~~~~~~~~~~~~~~~~

先用 ``--env.scene.num-envs 64 --agent.max-iterations 2`` 小规模验证，
确认首次 Warp 编译已完成。检查 ``nvidia-smi`` 和所选依赖组，关闭额外的视频录制。
训练时环境数按每张卡计算。播放和评估用较小的 ``--num-envs``。
没有 W&B 账号时可选择 ``--agent.logger tensorboard``。

没有桌面或只想在 CPU 验证
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

远程播放可选 ``--viewer viser``。要让 Warp 也看不到 GPU，可在进程启动前
隐藏可见设备。仿真调试示例如下。

.. code-block:: bash

   CUDA_VISIBLE_DEVICES="" uv run --extra cpu play-microduck \
     Mjlab-AMP-Flat-Microduck --agent zero --device cpu --viewer viser

若只需要观察已训练的轮滑起身策略，可直接运行
:doc:`独立 CPU 仿真 <installation>`。多卡配置见 :doc:`training/distributed_training`。

如何定位异常或检查碰撞
~~~~~~~~~~~~~~~~~~~~~~~~

- 出现 NaN、Inf 或策略输出异常时，先缩小环境数，按 :doc:`debugging/nan_guard`
  捕获状态，检查触发前的动作、速度和接触。
- 需要检查最终装配的机器人和地面时，按 :doc:`debugging/export_scene` 导出场景。
  导出前请使用空的独立目录。接触与奖励曲线的显示方法见 :doc:`viewers`。

mjlab 框架常见问题
------------------------

My contact sensor misses collisions when using decimation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With ``decimation > 1`` the physics runs multiple substeps per policy
step. A brief contact (e.g. a self collision or an illegal ground touch)
can appear and disappear within the substep loop, so by the time the
sensor is read, ``found`` is zero and the event is invisible to
rewards and terminations.

Set ``history_length`` on the ``ContactSensorCfg`` equal to your
decimation value. The sensor then stores force, torque, and distance
for the last *N* substeps. Your reward or termination function can
inspect the history to detect contacts that would otherwise be missed:

.. code-block:: python

    ContactSensorCfg(
        name="self_collision",
        ...,
        fields=("found", "force"),
        history_length=4,  # matches decimation=4
    )

    # In the reward/termination function:
    force_mag = torch.norm(sensor.data.force_history, dim=-1)  # [B, N, H]
    had_contact = (force_mag > 10.0).any(dim=1).any(dim=-1)    # [B]

See :ref:`contact-sensor-history` for full details.

.. note::

   Feet ground sensors with ``track_air_time=True`` already accumulate
   contact state across substeps, so they do not need history.

.. _faq-sim-forward:

When do I need to call ``sim.forward()``?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Short answer: you almost certainly don't.

``sim.forward()`` wraps MuJoCo's ``mj_forward``, which runs the full forward
dynamics pipeline (kinematics, contacts, forces, constraint solving, sensors)
but skips integration, leaving ``qpos``/``qvel`` unchanged. It brings all
derived quantities in ``mjData`` (``xpos``, ``xquat``, ``site_xpos``,
``cvel``, ``sensordata``, etc.) into a consistent state with the current
``qpos``/``qvel``.
The environment's ``step()`` method calls it once per step, right before
observation computation, so observations and commands always see fresh
derived quantities. Termination, reward, and step/interval events run
*before* this call and therefore see derived quantities that are stale by
one physics substep, a deliberate tradeoff that avoids a second
``forward()`` call while keeping the MDP well-defined (the staleness is
consistent across all envs and all steps). Because events run before the
call, any state they write (e.g. a velocity push) is refreshed by it and
visible to the same step's observations.

The one case where this matters is if you write an event or command that
both writes state and reads derived quantities in the same function. For
example, if Event A calls ``entity.write_root_velocity_to_sim()`` (which
modifies ``qvel``) and then immediately reads ``entity.data.root_link_vel_w``
(which comes from ``cvel``), the read will see stale values from before the
write.

.. warning::

   Write methods (``write_root_state_to_sim``, ``write_joint_state_to_sim``,
   etc.) modify ``qpos``/``qvel`` directly. Read properties
   (``root_link_pose_w``, ``body_link_vel_w``, etc.) return derived
   quantities that are only current as of the last ``sim.forward()`` call.
   If you need to write then read in the same function, call
   ``env.sim.forward()`` between them.

For a deeper explanation, see `Discussion #289
<https://github.com/mujocolab/mjlab/discussions/289>`_.

Why aren't my training runs reproducible even with a fixed seed?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

MuJoCo Warp does not yet guarantee determinism, so running the same
simulation with identical inputs may produce slightly different outputs.
This is a known limitation being tracked in
`mujoco_warp#562 <https://github.com/google-deepmind/mujoco_warp/issues/562>`_.

Until determinism is implemented upstream, mjlab training runs will not be
perfectly reproducible even when setting a seed.

My XML ``<option>`` flags are not taking effect
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If you set simulation options like ``<flag contact="disable"/>`` in your
entity XML, they will be silently ignored. This is because mjlab composes
scenes by attaching entity specs into a parent scene spec using
``MjSpec.attach()``, which does not propagate ``<option>`` settings from
the child to the parent. This is a MuJoCo design decision: there is no
sensible way to merge engine options (timestep, gravity, solver settings,
etc.) across multiple attached models.

To configure simulation options, use :class:`~mjlab.sim.sim.MujocoCfg` in
your task's Python config:

.. code-block:: python

   from mjlab.sim.sim import MujocoCfg, SimulationCfg

   sim=SimulationCfg(
       mujoco=MujocoCfg(
           disableflags=("contact",),
           # timestep=0.01, gravity=(0, 0, -9.81), etc.
       ),
   )

``MujocoCfg`` applies options directly to the compiled model, so they
always take effect. mjlab will emit a warning if it detects non-default
``<option>`` fields on an attached entity spec.

Rendering & Visualization
-------------------------

What visualization options are available?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

mjlab currently supports two visualizers for policy evaluation and
debugging:

- **Native MuJoCo visualizer** - the built-in visualizer that ships with MuJoCo.
- **Viser** - `Viser <https://github.com/nerfstudio-project/viser>`_,
  a web-based 3D visualization tool.

We are exploring **training-time visualization** (e.g., live rollout viewers),
but this is not yet available.

As an alternative, mjlab supports **video logging to Weights & Biases
(W&B)**, so you can monitor rollout videos directly in the experiment dashboard.

How many environments can I visualize at once?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Viewers render a small number of environments for performance reasons.

- **Offscreen renderer** (for video recording): Renders the tracked
  environment plus its nearest neighbors. The count is controlled by
  ``ViewerConfig.max_extra_envs`` (default 2).
- **Native/Viser viewers**: Limited by MuJoCo's geometry buffer
  (default 10,000 geoms). The viewer shows whichever environments fit
  within the geometry budget.

Why are my fixed-base robots all stacked at the origin instead of in a grid?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Fixed-base robots require an **explicit reset event** to position them at
their ``env_origins``. If your robots appear stacked at (0, 0, 0):

**Common causes:**

1. **Missing reset event** - Most common issue.
2. **env_spacing is 0 or very small** - Check your ``SceneCfg(env_spacing=...)``.
   Even with proper reset events, if ``env_spacing=0.0``, all robots will
   be at the same position. If ``env_spacing`` is very small (e.g., 0.01),
   they'll be clustered in a tiny area that looks like a line from a distance.

**Solution**: Add a reset event that calls ``reset_root_state_uniform``:

.. code-block:: python

   # In your ManagerBasedRlEnvCfg
   events = {
     # For positioning the base of the robot at env_origins.
     "reset_base": EventTermCfg(
       func=mdp.reset_root_state_uniform,
       mode="reset",
       params={
         "pose_range": {},  # Empty = use default pose + env_origins
         "velocity_range": {},
       },
     ),
     # ... other events
   }


**Why this is needed**: Fixed-base robots are automatically wrapped in mocap
bodies by ``auto_wrap_fixed_base_mocap()``, but mocap positioning only happens
when you explicitly call a reset event. The ``env_origins`` offset is applied
inside ``reset_root_state_uniform()`` at line 131 of ``envs/mdp/events.py``.

See `issue #560 <https://github.com/mujocolab/mjlab/issues/560>`_ for examples.

How does env_origins determine robot layout?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Robot spacing depends on your terrain configuration:

**Plane terrain** (``terrain_type="plane"``):
  - Creates an approximately square grid automatically
  - Grid size: ``ceil(sqrt(num_envs))`` rows x cols
  - Spacing controlled by ``env_spacing`` parameter (default: 2.0m)
  - Examples with ``env_spacing=2.0``:
    - 32 envs → 7x5 grid spanning 12m x 8m
    - 4096 envs → 64x64 grid spanning 126m x 126m
  - **Important**: If ``env_spacing=0``, all robots will be at (0, 0, 0)
  - Implementation: ``terrain_importer.py:_compute_env_origins_grid()``

**Procedural terrain** (``terrain_type="generator"``):
  - Origins loaded from pre-generated terrain sub-patches
  - Grid size: ``TerrainGeneratorCfg.num_rows x num_cols``
  - Row index = difficulty level (curriculum mode)
  - Column index = terrain type variant
  - **Important allocation behavior**: Columns (terrain types) are evenly distributed
    across environments, but rows (difficulty levels) are randomly sampled. This means
    multiple environments can spawn on the same (row, col) patch, leaving others unoccupied,
    even when ``num_envs > num_patches``.
  - Example: 5x5 grid (25 patches), 100 envs → each column gets exactly 20 envs,
    but those 20 are randomly distributed across 5 rows, so some patches remain empty.
  - Supports ``randomize_env_origins()`` to shuffle positions during training

How do I ensure each terrain type gets its own column?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set ``curriculum=True`` in your ``TerrainGeneratorCfg``. This makes column
allocation deterministic, with each column getting one terrain type based on
normalized proportions.

Example with 2 terrain types:

.. code-block:: python

   TerrainGeneratorCfg(
     num_rows=3,
     num_cols=2,
     curriculum=True,  # Required for deterministic column allocation!
     sub_terrains={
       "flat": BoxFlatTerrainCfg(proportion=0.5),  # Gets column 0
       "pillars": HfDiscreteObstaclesTerrainCfg(
         proportion=0.5,  # Gets column 1
       ),
     },
   )

Without ``curriculum=True``, every patch is randomly sampled and you'll get
a random mix of both terrain types scattered across all patches.

**Note**: When ``num_cols`` equals the number of terrain types, each terrain
gets exactly one column regardless of proportion values (they're normalized).
When ``num_cols > num_terrain_types``, proportions determine how many columns
each terrain type occupies.

What is flat patch sampling and how does it affect robot spawning?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Flat patch sampling detects flat regions on heightfield terrains where robots
can safely spawn. It uses morphological filtering on the heightfield to find
circular areas where height variation is within a tolerance.

Configure it on any sub-terrain via ``flat_patch_sampling``:

.. code-block:: python

   from mjlab.terrains.terrain_generator import FlatPatchSamplingCfg

   "obstacles": HfDiscreteObstaclesTerrainCfg(
     ...,
     flat_patch_sampling={
       "spawn": FlatPatchSamplingCfg(
         num_patches=10,      # patches to sample per sub-terrain
         patch_radius=0.5,    # flatness check radius (meters)
         max_height_diff=0.05,  # max height variation within radius
       ),
     },
   )

Then use ``reset_root_state_from_flat_patches`` as your reset event to spawn
robots on detected patches instead of at the sub-terrain center.

**Key details:**

- Only heightfield (``Hf*``) terrains support actual flat patch detection.
  Box terrains (``Box*``) don't have heightfield data to analyze.
- If any sub-terrain in the grid configures ``flat_patch_sampling``, the
  flat patches array is allocated for **all** cells. Sub-terrains that don't
  produce patches have their slots filled with the sub-terrain's spawn origin,
  so ``reset_root_state_from_flat_patches`` always gets valid positions.
- Without ``flat_patch_sampling``, use ``reset_root_state_uniform`` which
  spawns at the sub-terrain origin (``env_origins``) plus an optional random
  offset.

Development & Extensions
------------------------

Can I develop custom tasks in my own repository?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Yes, mjlab has a **plugin system** that lets you develop tasks in separate
repositories while still integrating seamlessly with the core:

- Your tasks appear as regular entries for the ``train`` and ``play`` commands.
- You can version and maintain your task repositories independently.

A complete guide will be available in a future release.

Assets & Compatibility
----------------------

What robots are included?
~~~~~~~~~~~~~~~~~~~~~~~~~

This branch includes the Microduck walking and passive-roller models.
Additional robots can be integrated through external task packages.

Can I use USD or URDF models?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

No, mjlab expects **MJCF (MuJoCo XML)** models.

- You will need to **convert** USD or URDF assets to MJCF.
- For many common robots, you can directly use
  `MuJoCo Menagerie <https://github.com/google-deepmind/mujoco_menagerie>`_,
  which ships high-quality MJCF models and assets.

反馈问题
--------

报告问题时请附任务 ID、使用的源码版本、GPU 型号、驱动和依赖组，以及可复现的
最小命令和异常堆栈。涉及动作数据时请给出模型类型和文件格式。
请先去除账号、凭据和不需要的本地路径。如果问题能在上游 mjlab 独立复现，
可参考 `上游问题记录 <https://github.com/mujocolab/mjlab/issues>`_。
