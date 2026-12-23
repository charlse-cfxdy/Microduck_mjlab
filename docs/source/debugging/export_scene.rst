.. _export-scene:

导出 Microduck 场景
==========================

``export-scene-microduck`` 将 MJCF 和网格写入本地目录，可在原生 MuJoCo
中检查几何、接触和模型装配。训练器导出的 ONNX、环境中的奖励和观测、
Python 端的 BAM 力矩计算均独立于场景文件。

.. warning::

   如果目标目录已经存在，导出程序会先删除整个目录。默认目标为 ``export/``。
   请指定独立的新路径，避免使用仓库根目录、资产目录或 ``logs/``。

.. code-block:: bash

   out=$(mktemp -d)
   uv run --extra cu128 export-scene-microduck microduck --output-dir "$out/robot"
   uv run --extra cu128 export-scene-microduck Mjlab-AMP-Flat-Microduck \
     --output-dir "$out/walk"
   uv run --extra cu128 export-scene-microduck Mjlab-AMP-Flat-Microduck-Roller \
     --output-dir "$out/roller" --zip True
   ls "$out"

- ``microduck`` 别名通过 ``get_microduck_robot_cfg()`` 加载步行资产。
  传任务 ID 可导出该任务组装的场景，轮滑模型请选择轮滑任务。
- 默认生成 ``scene.xml`` 和 ``assets/``，复制时保留二者的相对位置。
- ``--zip True`` 会将输出压缩为同名 ZIP 并移除解压目录。
- 通用命令 ``export-scene`` 还接受返回 ``EntityCfg`` 的
  ``package.module:factory`` 导入路径。

要查看带控制器的完整示例，请按 :doc:`../installation` 运行独立轮滑仿真。
