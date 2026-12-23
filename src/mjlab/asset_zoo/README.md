# Microduck 机器人资产

[模型工厂](robots/microduck/__init__.py)中的 `get_microduck_robot_cfg` 按
`rollers` 选择机器人。网格位于 [meshes/](robots/microduck/meshes/)。
直接复制 MJCF 时，保留 `mjcf/` 与 `meshes/` 的相对路径。

| 训练模型 | MJCF | 关节 |
| --- | --- | --- |
| Walk | [robot_walk.xml](robots/microduck/mjcf/robot_walk.xml) | 14 个主动关节 |
| Roller | [robot_rollers.xml](robots/microduck/mjcf/robot_rollers.xml) | 14 个主动关节和 4 个被动轮 |

`robot_rollers_9slice.xml` 是另一个轮滑模型文件，当前注册任务均使用上表中的模型。
两套模型都按左腿 5、颈头 4、右腿 5 的顺序控制舵机，准确的名称和顺序由
`MICRODUCK_ACTUATED_JOINTS` 定义。轮滑 XML 中的轮轴与舵机关节交错排列，
读取关节状态时按名称索引。

## 从动作到力矩

策略每 20 ms 输出 14 个动作。任务将它们换算为
`default_joint_pos + 0.25 × action` 弧度的关节目标。
[HD1910 BAM](../actuator/servo_bam/Feetech/README.md) 每 5 ms 根据目标、
状态和供电计算力矩，再交给 MJCF 的 `<motor>`。标称设置为 m6、7.4 V、
`kp_fw=5.0`。步行 AMP、轮滑 AMP 和 Tracking 的默认姿态可能不同，
部署时读取对应 ONNX 中的 `default_joint_pos` 和 `joint_names`。

## 检查训练场景

从仓库根目录执行。导出命令会替换目标目录，示例使用新建的临时目录。

```bash
out=$(mktemp -d)
uv run --extra cu128 export-scene-microduck Mjlab-AMP-Flat-Microduck \
  --output-dir "$out/walk"
uv run --extra cu128 export-scene-microduck Mjlab-AMP-Flat-Microduck-Roller \
  --output-dir "$out/roller"
```

导出结果包含 `scene.xml` 和 `assets/`。若要检查带策略和 BAM 控制的整套仿真，
可运行[独立轮滑仿真](../../../sim2sim/microduck/README.md)。
