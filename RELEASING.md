# Microduck-RL 发布检查

## 验证要发布的版本

先确认 `git status --short --branch` 显示 `main`，检查工作区和待发布提交。
使用 `git ls-tree -r --name-only HEAD` 查看发布文件，使用 `git remote -v` 核对目标仓库。

1. 核对 [README](README.md) 中的安装命令、8 个任务和相应的实验目录。
2. 确认步行、轮滑 MJCF 及网格、HD1910 参数及参考动作均由 Git 跟踪。
3. 检查许可声明、[更新记录](docs/source/changelog.rst)和第三方代码来源。
4. 检查发布清单，排除本地训练日志、策略权重、临时文件和凭据。

## 在独立目录复核源码包

从已提交的分支快照生成源码包。下列命令只读取当前提交，输出写入新目录。
未提交的修改和 Git 忽略的本地训练结果不会包含在包中。

```bash
out=$(mktemp -d)
git archive --format=tar.gz --prefix=microduck/ HEAD > "$out/microduck.tar.gz"
tar -xzf "$out/microduck.tar.gz" -C "$out"
(
  cd "$out/microduck"
  uv sync --locked --extra cu128
  uv run --extra cu128 list-envs-microduck
  uv run --extra cu128 train-microduck Mjlab-AMP-Flat-Microduck-Roller \
    --env.scene.num-envs 64 --agent.max-iterations 2 --agent.logger tensorboard
  policy=$(ls -t "$PWD"/logs/rsl_rl/microduck_amp_roller/*/*.onnx | head -n 1)
  cd sim2sim/microduck
  uv run python sim2sim_microduck.py --policy "$policy" --headless \
    --start standing --duration 1
)
```

确认训练目录生成 `.pt` 和 ONNX，独立仿真可以加载刚导出的策略。
两轮训练仅用于检查导出和加载流程，无法据此评价滑行效果。
发布完整训练项目时需包含根目录的 `motions/` 和 `sim2sim/`。
`microduck-rl` 的 wheel 仅打包 `src/mjlab/`，使用时保留 `mjlab` 导入路径。
如要另行发布软件包，需核对包名、版本、仓库地址和分发权限。

测试和文档构建命令见[开发说明](CONTRIBUTING.md)。
