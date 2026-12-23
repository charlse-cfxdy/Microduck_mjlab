.. _cloud-training:

在远程 GPU 上训练
========================

远程机器需要本仓库的完整源码、训练依赖和参考动作。以下路径均相对于远程仓库
根目录。先完成 :doc:`../installation` 的 CUDA 检查，再核对任务和数据。

.. code-block:: bash

   uv run --extra cu128 list-envs-microduck
   ls motions/tracking/microduck/npz/roller_50fps
   uv run --extra cu128 train-microduck Mjlab-AMP-Flat-Microduck-Roller \
     --env.scene.num-envs 2048 --agent.logger tensorboard \
     --agent.run-name remote_roller

远程运行与结果保存
------------------

- 可以在远程主机运行
  ``uv run --extra cu128 tensorboard --logdir logs/rsl_rl``，
  通过 SSH 端口转发在本地访问。无桌面环境下播放用 ``--viewer viser``。
- 将 ``--log-root`` 设为持久化存储中的实验目录，或在释放实例前复制完整运行目录。
  保存 ``.pt``、``params/``、对应 NPZ 和所用代码版本，便于在本地继续训练。
- 多卡实例可传 ``--gpu-ids all``。环境数按每张卡计算，详见
  :doc:`distributed_training`。

仓库中的 SkyPilot 模板
----------------------

``scripts/cloud/`` 保留了可选的云端任务模板。启动前确认云账号、GPU 配额、
计费设置、文件同步范围以及训练结果的持久化方式。

- ``train.yaml`` 以当前目录为工作区，在远程主机用 uv 安装源码。
  默认任务是步行 AMP，默认每卡 4096 个环境，训练 6000 轮。
  模板的 ``uv sync`` 和 ``uv run`` 没有指定 CUDA 依赖组。需要固定版本时，
  同时在两个命令中加入合适的 ``--extra``。
- 模板通过 ``file_mounts`` 挂载本地 ``~/.netrc``，训练默认使用 W&B。
  使用本地 TensorBoard 时，移除不需要的凭据挂载并在训练命令中加
  ``--agent.logger tensorboard``。检查同步目录中是否含有本地训练结果。
- ``train-docker.yaml`` 使用上游预构建镜像，默认没有将本仓库挂入容器。
  使用前应换成包含本仓库及动作数据的镜像，并为输出挂载持久化目录。
- ``sweep.yaml``、``sweep-cluster.yaml``、``sweep-agent.yaml`` 和
  ``sweep-launch.sh`` 用于 W&B 超参数搜索。检查搜索任务和每个试验的训练预算。

已配置好 SkyPilot 和云端环境时，可按需覆盖源码模板的参数。
执行下方命令会请求云资源。模板设置了空闲 5 分钟后自动销毁实例，
请提前配置结果保存路径。

.. code-block:: bash

   sky launch scripts/cloud/train.yaml \
     --env TASK=Mjlab-AMP-Flat-Microduck-Roller \
     --env NUM_ENVS=2048 --env MAX_ITERATIONS=6000

Tracking 还需要在模板的训练命令中传入参考动作路径或 W&B 资产名。
任务结束后检查 ``sky status`` 和云端运行状态，确认结果已经保存。
