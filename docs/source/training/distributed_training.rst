.. _distributed-training:

单卡与多卡训练
==========================

训练默认使用第一个可见设备。用 ``--gpu-ids`` 选择设备，编号以当前进程的
``CUDA_VISIBLE_DEVICES`` 为准。以下示例假设机器至少有两张可见 GPU。

.. code-block:: bash

   uv run --extra cu128 train-microduck Mjlab-AMP-Flat-Microduck \
     --gpu-ids '[0, 1]' --env.scene.num-envs 2048 \
     --agent.logger tensorboard --agent.run-name walk_dual

- 单卡用 ``--gpu-ids '[0]'``，所有可见卡用 ``--gpu-ids all``。
- 若启动前设置 ``CUDA_VISIBLE_DEVICES=2,3``，示例中的 ``[0, 1]`` 对应物理卡 2 和 3。
- CPU 调试可使用 ``--gpu-ids None`` 并减小环境数。单卡和 CPU 都直接启动。

环境数与采样量
--------------

``--env.scene.num-envs`` 是每张卡的环境数。默认每个环境采样 24 个控制步，
每轮采样总数等于每卡环境数乘以每个环境的步数，再乘以 GPU 数量。
示例的两张卡每轮共采样 98,304 步，与单卡 4096 个环境相同。

若每卡环境数不变，增加 GPU 会增加每轮的样本量。训练器不会自动修改
``--agent.max-iterations``。比较实验时先确定要保持每轮样本量还是总采样量，
再调整每卡环境数或迭代数。实际训练用时还受通信、显存和吞吐量影响。

进程与日志
----------

训练入口用 ``torchrunx`` 为每张卡创建进程。每个进程持有独立的环境、策略副本
和采样缓冲区，随机种子为 ``agent.seed + rank``。RSL-RL 在更新时同步梯度。
主进程负责写入参数文件并录制训练视频。

多进程日志默认位于本次运行的 ``torchrunx/`` 目录。使用
``--torchrunx-log-dir /path/to/logs`` 改变路径，或用
``--torchrunx-log-dir ""`` 关闭该文件日志。环境变量 ``TORCHRUNX_LOG_DIR``
优先于命令行设置。模型和训练指标的存储规则见 :doc:`../../microduck_cli`。
