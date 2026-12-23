.. _viewers:

播放与录像
====================

使用 ``play-microduck`` 加载对应任务的 ``.pt``。命令默认选择 ``--viewer auto``，
检测到 ``DISPLAY`` 或 ``WAYLAND_DISPLAY`` 时使用原生 MuJoCo 窗口，
否则启动 Viser 网页查看器。可在没有检查点时先用零动作预览步行场景。

.. code-block:: bash

    uv run --extra cu128 play-microduck Mjlab-AMP-Flat-Microduck \
      --agent zero --num-envs 1 --viewer viser

录制本地策略时，下面的命令选择最近保存的 ``walk_amp`` 模型。
用鼠标调整视角后，关闭桌面窗口即可在检查点旁找到 MP4。
Tracking 播放还需提供 ``--motion-file``，详见 :doc:`training/motion_imitation`。

.. code-block:: bash

    pt=$(ls -t logs/rsl_rl/microduck_amp/*_walk_amp/model_*.pt | head -n 1)
    uv run --extra cu128 play-microduck Mjlab-AMP-Flat-Microduck \
      --viewer native --checkpoint-file "$pt" --record-video True

选择查看器
----------

.. list-table::
   :header-rows: 1
   :widths: 26 37 37

   * - 用途
     - Native
     - Viser
   * - 打开方式
     - 本机 MuJoCo 窗口
     - 浏览器访问终端给出的地址
   * - 检查平衡
     - 鼠标拖动刚体施力
     - 可通过 :ref:`事件 <events>` 配置推动
   * - 多环境显示
     - ``<`` 和 ``>`` 切换，``A`` 同时显示
     - 下拉列表选择环境
   * - 训练诊断
     - ``P`` 查看奖励曲线
     - Rewards、Metrics 和接触可视化
   * - 动作控制
     - 暂停、重置和调整速度
     - AMP 可调整速度指令，Tracking 可查看参考帧

Native 窗口
-----------

.. figure:: _static/native_viewer.png
   :width: 100%
   :alt: mjlab Native 窗口与奖励曲线

   mjlab 框架的 Native 界面示例。

空格暂停或继续，Enter 重置，``+`` 和 ``-`` 调整仿真速度。按 ``R`` 切换调试绘制，
按 ``P`` 在右侧查看各奖励项随时间的变化，重置时曲线会清空。
这些按键适用于 ``play-microduck``。独立 sim2sim 程序使用自己的按键映射。

测试起身策略时，可拖动躯干施加外力，释放后观察机器人是否站稳并继续运动。
鼠标扰动通过 ``mj_applyFT`` 转为广义力，与程序施加的外力共同作用。
Native 会同步几何体、颜色、姿态和惯量等可视属性，适合检查域随机化的效果。

Viser 网页查看器
----------------

.. figure:: _static/viser_viewer.png
   :width: 100%
   :alt: mjlab Viser 网页查看器

   mjlab 框架的 Viser 界面示例。

启动时终端会显示服务地址，默认端口为 8080。在远程 GPU 上运行时可通过 SSH
端口转发访问。按 Ctrl+C 退出。控件取决于任务、检查点和传感器配置。

- **Controls** 可暂停、重置、修改播放速度与相机跟踪方式，并显示碰撞点和接触力。
  在 Scene 中可调整环境光与方向光，改动只在当前会话生效。
- **Rewards** 和 **Metrics** 显示各奖励项与环境指标。使用已训练策略播放时，
  **Checkpoints** 可切换检查点，便于比较不同迭代的表现。
- **Groups** 控制几何体和站点分组。添加相机传感器后，**Camera Feeds**
  可预览 RGB 和深度图，调整深度显示范围及相机视锥。
- Viser 每帧同步刚体位姿，构建场景时写入网格的颜色和几何尺寸可能无法反映
  单个环境的随机化结果。需要验证这些项目时可使用 Native。

相机和调试绘制
--------------

任务用 ``ManagerBasedRlEnvCfg.viewer`` 设置相机。Microduck 的相机配置在
``src/mjlab/viewer/microduck/viewer_config_microduck.py``，默认跟随躯干。

.. code-block:: python

   from mjlab.viewer import ViewerConfig

   viewer = ViewerConfig(
     origin_type=ViewerConfig.OriginType.ASSET_BODY,
     entity_name="robot",
     body_name="trunk_base",
     distance=0.55,
     elevation=-12.0,
     azimuth=120.0,
     fovy=50.0,
   )

可选 ``WORLD``、``ASSET_ROOT`` 或 ``ASSET_BODY``，分别对应世界坐标系、
实体根节点和指定刚体。``env_idx`` 选择初始显示环境，``width`` 和 ``height``
决定离屏分辨率。``enable_shadows`` 和 ``enable_reflections`` 控制渲染效果。
``viser_environment_intensity`` 和 ``viser_default_lights`` 单独配置网页照明。

两种查看器共用 ``DebugVisualizer``，可绘制速度箭头、目标点、圆柱体、惯量椭球、
坐标系和半透明参考模型。可用这些标记检查速度指令方向与参考姿态。

录制视频
--------

**Native 相机录像** 使用 ``--record-video True``，要求已加载策略并选择
``--viewer native``。程序按仿真时间从物理子步采样 60 fps，保留相机移动和鼠标
扰动的效果，窗口中的操作面板不会录入。关闭窗口或按 Ctrl+C 后输出
``model_N_native_<时间戳>.mp4``。可用 ``--video-width`` 和 ``--video-height``
覆盖初始窗口分辨率。编码慢时回放会变慢，控制频率仍为 50 Hz。

**离屏录像** 使用 ``--video True`` 和 ``--video-length``，按环境控制步数
限制片段长度。以下示例沿用前面的 ``pt``，在 ``videos/play/`` 中保存 300 步
（约 6 秒）的仿真画面。录像结束后查看器继续运行。

.. code-block:: bash

   uv run --extra cu128 play-microduck Mjlab-AMP-Flat-Microduck \
     --checkpoint-file "$pt" --viewer viser --video True --video-length 300

Citation
--------

If you use the Viser viewer in your research, consider citing:

.. code-block:: bibtex

    @article{yi2025viser,
        title={Viser: Imperative, web-based 3d visualization in python},
        author={Yi, Brent and Kim, Chung Min and Kerr, Justin and Wu, Gina and Feng, Rebecca and Zhang, Anthony and Kulhanek, Jonas and Choi, Hongsuk and Ma, Yi and Tancik, Matthew and Kanazawa, Angjoo},
        journal={arXiv preprint arXiv:2507.22885},
        year={2025}
    }
