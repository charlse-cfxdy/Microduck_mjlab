.. _motion-imitation:

Tracking 动作跟踪与评估
================================

Tracking 用一份指定的参考动作训练策略。适合复现舞蹈、起坐、踢腿或轮滑片段。
如果希望实时改变速度和转向，参阅 :doc:`../../microduck_amp` 和
:doc:`../../microduck_amp_roller`。

选择模型和参考动作
------------------

仓库已经提供 50 Hz 的 NPZ，首次使用可以跳过 CSV 转换。以下路径相对于
``motions/tracking/microduck/npz/``。

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - 目录
     - 可选片段
   * - ``mimic_50fps/``
     - 步行模型的 ``dance``、``ground_pick``、``kick_left``、``kick_right``、
       ``roulade``、``sit`` 和 ``stand_up``。
   * - ``loco_50fps/``
     - 步行片段 ``walk_sim``，同时用于步行 AMP。
   * - ``roller_50fps/``
     - 轮滑模型的葫芦步 ``roller_skating``。

标准版 actor 接收 85 维观测。No-State 移除了锚点相对位置
``motion_anchor_pos_b`` 和机身线速度 ``base_lin_vel``，保留 79 维输入。
两个版本的 critic 均为 220 维。两种模型都输出 14 个舵机动作。
轮滑版的 4 个被动轮只在初始化时设置轮角与轮速，跟踪奖励约束左右踝架和其他目标刚体。

以下两组变量任选一组，在同一 Bash 终端继续后面的命令。
要选 No-State，需同时改变任务 ID 和实验目录名。

.. code-block:: bash

   # 步行模型，舞蹈
   task=Mjlab-Tracking-Flat-Microduck
   experiment=microduck_tracking
   clip=dance
   motion=motions/tracking/microduck/npz/mimic_50fps/$clip.npz

.. code-block:: bash

   # 轮滑模型，葫芦步
   task=Mjlab-Tracking-Flat-Microduck-Roller
   experiment=microduck_tracking_roller
   clip=roller_skating
   motion=motions/tracking/microduck/npz/roller_50fps/$clip.npz

仅当想选择 No-State 时，再执行一次下面的命令。

.. code-block:: bash

   task=${task}-No-State-Estimation
   experiment=${experiment}_no_state

训练与播放
----------

.. code-block:: bash

   uv run --extra cu128 train-microduck "$task" \
     --env.commands.motion.motion-file "$motion" \
     --env.scene.num-envs 4096 --agent.seed 42 \
     --agent.run-name "$clip" --agent.logger tensorboard

默认训练 8000 轮，每 1000 轮保存一次。要快速验证，改用
``--env.scene.num-envs 64 --agent.max-iterations 2``。
运行名包含动作名，便于从同一实验目录中区分不同动作。

.. code-block:: bash

   run=$(ls -d logs/rsl_rl/"$experiment"/*_"$clip" | tail -n 1)
   pt=$(ls -v "$run"/model_*.pt | tail -n 1)
   uv run --extra cu128 play-microduck "$task" \
     --motion-file "$motion" --checkpoint-file "$pt" --num-envs 1 --viewer native

可改用 ``--viewer viser`` 在网页中查看。检查场景时，将
``--checkpoint-file "$pt"`` 换成 ``--agent zero``。
零动作会发送默认关节目标。若要直接查看原始动作，转换 CSV 时使用
``--render True`` 输出视频。

定量评估
--------

.. code-block:: bash

   uv run --extra cu128 evaluate-microduck "$task" \
     --checkpoint-file "$pt" --motion-file "$motion" --num-envs 128 \
     --output-file "$run/evaluation.json"

评估从动作开头开始，沿用训练时的物理随机化、观测噪声和偏差终止条件，
关闭定时推动。每个环境只统计首个回合，自动重置后的状态不参与误差计算。
播放则关闭了观测噪声和部分偏差终止条件，因此观看结果和评估数值需要分开解读。

.. list-table::
   :header-rows: 1
   :widths: 33 67

   * - JSON 字段
     - 怎样解读
   * - ``success_rate``
     - 到达回合时间上限且没有触发失败终止的比例。当前训练回合上限为 10 秒。
   * - ``mpkpe``
     - 世界坐标系关键刚体的平均位置误差，单位 m，包含整体漂移。
   * - ``r_mpkpe``
     - 对齐机器人根部位置与航向后的平均位置误差，单位 m。
   * - ``joint_vel_error``
     - 关节速度均方根误差，单位 rad/s。
   * - ``ee_pos_error``、``ee_ori_error``
     - 两侧踝架和 ``jaw_soft`` 的相对位置、姿态误差，单位 m、rad。

同时看成功率和误差。早早终止的模型只有很少的有效步，平均误差偏小也可能来自
评估时间较短。比较两次训练时，使用同样的任务、参考文件和环境数。

继续训练
--------

.. code-block:: bash

   uv run --extra cu128 train-microduck "$task" \
     --env.commands.motion.motion-file "$motion" --env.scene.num-envs 4096 \
     --agent.resume True --agent.load-checkpoint "$pt" \
     --agent.max-iterations 5000 --agent.run-name "${clip}_resume" \
     --agent.logger tensorboard

沿用对应模型、观测版本和参考动作。训练会额外运行 5000 轮，生成独立目录。
导出的 ONNX 输入包括 ``obs`` 和 ``time_step``，输出包括 ``actions``、
参考关节角与速度、15 个目标刚体的世界位姿和速度。部署到其他运行环境时，
需要按相同的参考帧构造观测。独立仿真程序 sim2sim 仅支持轮滑 AMP 策略。

从 CSV 制作新动作
-----------------

每一帧提供 21 个有限数值，至少 3 帧。带表头时按列名重排，无表头时按下列顺序。
根位置用米，关节角用弧度。输入四元数为 XYZW，NPZ 中为 WXYZ。

.. code-block:: text

   root_pos_x, root_pos_y, root_pos_z
   root_rot_x, root_rot_y, root_rot_z, root_rot_w
   left_hip_yaw, left_hip_roll, left_hip_pitch, left_knee, left_ankle
   neck_pitch, head_pitch, head_yaw, head_roll
   right_hip_yaw, right_hip_roll, right_hip_pitch, right_knee, right_ankle

下面将文件写入新的临时目录，保留仓库中的 NPZ。舞蹈示例的高度修正为 5 mm，
其他片段应根据各自的根高度选择偏移。输出帧率必须与策略控制频率一致。

.. code-block:: bash

   out=$(mktemp -d)
   csv=motions/tracking/microduck/csv
   uv run --extra cu128 csv-to-npz-microduck \
     --input-file "$csv/mimic_30fps/dance.csv" --output-file "$out/dance.npz" \
     --input-fps 30 --output-fps 50 --root-z-offset 0.005 --device cpu

   uv run --extra cu128 csv-to-npz-microduck --rollers True \
     --input-file "$csv/roller_30fps/roller_skating.csv" \
     --output-file "$out/roller_skating.npz" --input-fps 30 --output-fps 50

轮滑转换额外写入 ``passive_joint_names``、``passive_joint_pos`` 和
``passive_joint_vel``，顺序是左前、左后、右前、右后。轮速按平地无纵向滑移估算，
离地或打滑时仅作近似。将前面的 ``motion`` 改为新生成的对应文件即可训练。

- ``--line-range '(1,300)'`` 选取前 300 帧，帧号从 1 开始、包含两端且跳过表头。
- ``--render True`` 在 NPZ 旁生成同名 MP4。
- ``--upload-to-wandb True`` 可将动作上传到已配置的 W&B。训练时可用
  ``--registry-name`` 指向该动作资产。

快速复制命令可查看仓库中的 ``USER_CLI/tracking/microduck_tracking_user.txt``。
