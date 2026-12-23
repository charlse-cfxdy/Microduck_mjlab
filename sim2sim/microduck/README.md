# Microduck 轮滑与跌倒恢复 sim2sim

将整个 `microduck/` 目录和自己导出的轮滑 AMP 策略复制到目标机器。目录内包含
轮滑 MJCF 及其网格、平地场景和 Feetech HD1910 BAM m6 参数。仿真和推理均使用 CPU。
仓库不含预训练权重。如何选择训练结果见[策略验证指南](../README.md)。

## 运行

在 `microduck/` 目录用 Python 3.12–3.14 运行。首次执行时，`uv` 按
`pyproject.toml` 安装 MuJoCo、NumPy 和 ONNX Runtime。
以下示例假设你将普通轮滑策略保存为 `skating.onnx`，将轮滑起身策略保存为
`recovery.onnx`。也可以直接传入文件的绝对路径。

```bash
# 从站姿开始滑行
uv run python sim2sim_microduck.py --policy skating.onnx --vx 0.25

# 使用起身策略从俯卧开始，并记录控制周期数据
uv run python sim2sim_microduck.py --policy recovery.onnx --headless \
  --start prone --vx 0.25 --duration 8 --csv results/recovery.csv

# 查看模型内嵌的观测、动作和舵机参数
uv run python sim2sim_microduck.py --policy skating.onnx --metadata
```

也可使用已激活的 Conda `robolab` 环境。已验证 Python 3.11、MuJoCo 3.3.3、
NumPy 1.26.0 和 ONNX Runtime 1.27.0。

```bash
uv run --no-project --python "$CONDA_PREFIX/bin/python" python sim2sim_microduck.py \
  --policy skating.onnx
```

窗口里按 W/S 调整前进速度，A/D 调整转向，空格将速度指令清零，
R 按所选姿势重置。默认测试 30 秒仿真时间。无窗口模式按计算速度运行。
macOS 上打开窗口时请用 `uv run mjpython sim2sim_microduck.py --policy skating.onnx`。
普通轮滑策略使用默认站姿。起身策略可通过 `--start` 选择 `standing`、`prone`、`supine`、`left` 或
`right`。从命令行给出的局部速度会限制在训练范围，前进速度为
`[-0.25, 0.55] m/s`，偏航速度为 `[-0.5, 0.5] rad/s`，侧向速度固定为 0。

## 策略与仿真

- 输入 `obs` 是 `float32[1,51]`。顺序为机身角速度（3）、机身坐标系投影重力（3）、
  相对默认姿态的关节位置（14）、关节速度（14）、上一步原始动作（14）和速度指令（3）。
  输出 `actions` 是 `float32[1,14]`，位置目标为默认姿态加 `0.25 × actions`。
  观测归一化已包含在 ONNX 中。
- 物理步长是 5 ms，每 4 个物理步运行一次策略。14 个主动关节由 HD1910 的 m6
  力矩和摩擦模型驱动，四个滚轮关节被动转动。默认使用 7.4 V、固件增益 5.0，
  以及名义回放条件下的零指令延迟、零压降和无观测噪声。
  `--motor-lag 4 --voltage-sag 0.1` 可固定加入 20 ms 延迟和负载压降。
- 倾角超过 40° 或机身高度低于 0.09 m 时，给策略的速度指令归零。
  倾角小于 25° 且高度超过 0.103 m 持续 0.2 秒后，恢复请求的速度指令。
  CSV 同时记录请求值和策略实际收到的指令。
- 部署场景使用原生 MuJoCo 的接触求解与固定参数。训练域随机化、参考轨迹起步和
  恢复课程属于训练流程。HD1910 实现保留原 BAM 许可证，见 [LICENSE-BAM](LICENSE-BAM)。
