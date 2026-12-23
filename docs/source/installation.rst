.. _installation:

安装与环境自检
==========================

完整训练需要本仓库的源码和 ``motions/`` 中的动作数据。
已有轮滑 AMP 的 ONNX 文件时，可以直接使用下方的独立 CPU 仿真。

获取源码
--------

如果已有本地仓库或解压后的源码包，进入包含 ``pyproject.toml``、
``uv.lock`` 和 ``motions/`` 的目录，直接安装依赖。
从远程下载时，按提示输入 Microduck-RL 的实际仓库地址。

.. code-block:: bash

   read -r -p "仓库地址 " repo_url
   git clone --branch main --single-branch "$repo_url" Microduck-RL
   cd Microduck-RL

Python 发行包名为 ``microduck-rl``，代码导入路径为 ``mjlab``。
建议在项目自己的虚拟环境中安装，以免与其他版本的 mjlab 共用导入路径。

安装 uv
-------

以下示例使用 Linux 和 Bash。根项目支持 Python 3.10 至 3.14，
``.python-version`` 选择 3.13。已有 uv 时运行 ``uv --version`` 确认可用。
尚未安装时可使用 `uv 安装指南 <https://docs.astral.sh/uv/>`_ 中的安装脚本。

.. code-block:: bash

   curl -LsSf https://astral.sh/uv/install.sh | sh
   source "$HOME/.local/bin/env"
   uv --version

.. _install-uv-develop:

选择训练环境
------------

大规模并行训练建议使用 Linux 和 NVIDIA GPU。先运行 ``nvidia-smi``
查看驱动和可用显存。项目在 ``pyproject.toml`` 中定义四个互斥的依赖组，
安装与后续运行应选择同一个组。

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - 依赖组
     - 用途
   * - ``cu128``
     - 本手册的示例环境。选择 PyTorch 2.11.0 的 CUDA 12.8 构建和
       Warp 1.18.0 的 CUDA 12 构建。
   * - ``cu130``
     - 适用于驱动支持 CUDA 13.0 的机器。
   * - ``cu126``
     - 使用 PyTorch 的 CUDA 12.6 构建。Blackwell GPU 请选兼容的更新构建。
   * - ``cpu``
     - 本地数据处理、检查任务和小规模调试。大批量训练速度受限。

.. code-block:: bash

   uv sync --locked --extra cu128
   uv run --extra cu128 list-envs-microduck
   uv run --extra cu128 python - <<'PY'
   import torch
   print("torch", torch.__version__, "CUDA", torch.version.cuda)
   print("GPU", torch.cuda.is_available(), torch.cuda.device_count())
   PY

``uv sync`` 根据锁文件创建或更新根目录下的 ``.venv/``。
列表应包含 4 个 AMP 和 4 个 Tracking 任务。GPU 训练前应看到
``GPU True`` 和至少一个可见设备。首次训练需要编译 Warp 内核，
可按 :doc:`tutorials` 用两个迭代验证整个流程。

只用 CPU 检查项目时，可单独使用以下命令。训练入口在 CPU 模式下还需
``--gpu-ids None``，播放和评估使用 ``--device cpu``。

.. code-block:: bash

   uv sync --locked --extra cpu
   uv run --extra cpu list-envs-microduck

独立 CPU 仿真
-------------

仓库内的 ``sim2sim/microduck/`` 是独立的 uv 项目。它使用 Python 3.12 至 3.14、
原生 MuJoCo、NumPy 和 ONNX Runtime。请自行提供轮滑策略，仓库不含预训练权重。
将该目录和 ONNX 复制到另一台机器即可独立运行。

完成 :doc:`轮滑起身训练 <../microduck_amp_roller>` 后，在仓库根目录选取最近导出的
模型，也可以手动将 ``policy`` 设为 ONNX 的绝对路径。

.. code-block:: bash

   experiment=microduck_amp_roller_recovery
   policy=$(ls -t "$PWD"/logs/rsl_rl/"$experiment"/*/*.onnx | head -n 1)
   (
     cd sim2sim/microduck
     uv run python sim2sim_microduck.py --policy "$policy" --metadata
     uv run python sim2sim_microduck.py --policy "$policy" --headless \
       --start prone --vx 0.25 --duration 8 --csv results/recovery.csv
   )

终端会显示仿真时间、基座位置和恢复状态。运行记录位于
``sim2sim/microduck/results/recovery.csv``。如需交互，去掉 ``--headless``。
普通滑行策略请使用 ``--start standing``。起身策略的可选起点有 ``standing``、``prone``、``supine``、``left`` 和 ``right``。
控制按键、电机延迟和压降设置见该目录下的 ``README.md``。

常见问题
--------

- 找不到 ``train-microduck`` 时，检查当前目录、分支和 ``uv sync`` 的输出。
  上游发行包和预构建镜像可能缺少这些命令或动作文件。
- 能列出任务但 CUDA 不可用时，检查显卡驱动、所选依赖组和
  ``CUDA_VISIBLE_DEVICES``。容器内也需能访问 GPU。
- 远程机器上没有桌面时，播放可加 ``--viewer viser``。
  Linux 离屏渲染默认使用 EGL，录制视频还需要可用的图形环境。
- 更多排查方法见 :doc:`faq`。
