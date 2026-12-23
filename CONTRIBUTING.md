# 参与 Microduck 开发

从 `main` 分支创建工作分支。按[安装指南](docs/source/installation.rst)
同步本地环境，并用 `uv run --extra cu128 list-envs-microduck` 核对任务。
使用其他依赖组时，同步替换示例中的 `cu128`。

## 验证修改

按修改范围选择测试，以下示例覆盖步行、轮滑、恢复和 Tracking。

```bash
uv run --extra cu128 pytest tests/test_amp_task.py tests/test_amp_rewards.py
uv run --extra cu128 pytest tests/test_amp_roller.py tests/test_amp_walk_recovery.py
uv run --extra cu128 pytest tests/test_microduck_tracking.py
```

如果 pytest 自动加载了系统 ROS 插件并提示缺少 `lark`，可在测试命令前加
`env -u PYTHONPATH`。详见[开发与验证](docs/source/contributing.rst)。

提交前执行 `make check`，创建 PR 前执行 `make test`。
如果已同步指定的 GPU 环境，可在命令前加 `UV_NO_SYNC=1` 复用当前依赖。
用户可见的变更在[更新记录](docs/source/changelog.rst)的
“Upcoming version (not yet released)”下按 Added、Changed 或 Fixed 分类记录。

## 更新文档

- 任务 ID、实验目录或导出接口变化时，同步更新 [README](README.md)、
  [命令行手册](docs/microduck_cli.md) 和相应的训练指南。
- 改动控制频率、模型、舵机参数或关节顺序后，核对
  [sim2sim](sim2sim/README.md) 的独立资产与控制代码。
- 请勿提交本地训练日志、临时导出或账号凭据。提交前检查 `git status`。

在本地构建并打开 `docs/_build/index.html` 检查目录、链接和代码块。

```bash
uv run --extra cu128 --group docs sphinx-build -W -j auto docs docs/_build
```

项目沿用 [Apache 2.0](LICENSE)。第三方代码和资产请保留相应的许可与来源。
