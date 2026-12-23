开发与验证
======================

先按 :doc:`installation` 安装项目依赖，从 ``main`` 创建工作分支。
开发时从 :doc:`tutorials` 定位配置，在 :doc:`training/rsl_rl` 查看任务注册方式。

针对改动运行测试
----------------

.. code-block:: bash

   uv run --extra cu128 pytest tests/test_amp_task.py tests/test_amp_rewards.py
   uv run --extra cu128 pytest tests/test_amp_roller.py tests/test_amp_walk_recovery.py
   uv run --extra cu128 pytest tests/test_microduck_tracking.py

如果 pytest 在收集测试前加载了系统 ROS 的 ``launch_testing`` 插件，
并提示找不到 ``lark``，可在当前命令中临时清除外部 Python 搜索路径。
这不会更改终端的 ROS 设置。

.. code-block:: bash

   env -u PYTHONPATH uv run --extra cu128 pytest tests/test_microduck_tracking.py

提交前运行 ``make check`` 做格式化、lint 和类型检查。创建 PR 前用
``make test`` 跑完整套件。已用 ``uv sync`` 安装所选依赖组时，
可用 ``UV_NO_SYNC=1 make check`` 和 ``UV_NO_SYNC=1 make test``
复用当前环境。使用 ``make test-fast`` 可以在开发过程中跳过慢测试。

用户可见的变化需要更新 :doc:`changelog` 的
“Upcoming version (not yet released)” 部分，按 Added、Changed 或 Fixed 分类。
提交说明中写明复现命令、使用的模型和动作文件，以及跑过的测试。

本地文档
--------

.. code-block:: bash

   uv run --extra cu128 --group docs sphinx-build -W -j auto docs docs/_build

打开 ``docs/_build/index.html`` 查看结果。需要边写边预览时使用
``uv run --extra cu128 --group docs sphinx-autobuild docs docs/_build``。

修改任务名、参数和默认目录时，同步更新仓库 README、:doc:`../microduck_cli`
与对应训练指南。若修改了动作或观测接口，复查导出的 ONNX 以及独立仿真包。
验证训练命令时可以用 ``--log-root`` 将临时结果写到独立目录。
