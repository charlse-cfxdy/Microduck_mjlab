# Microduck 仿真吞吐量测试

在仓库根目录运行，默认依次测试步行 AMP、葫芦步 AMP 和步行模型 Tracking。
脚本使用 CUDA 同步计时，需要可用的 GPU。

```bash
uv run --extra cu128 scripts/benchmarks/measure_throughput.py \
  --num-envs 4096 --output-dir benchmark_results
```

`Physics SPS` 只测物理推进并折算到每秒控制步数，`Env SPS` 计入完整环境更新。
比较结果时使用相同环境数、硬件和任务。Tracking 默认选仓库内的 `dance.npz`，
可用 `--tracking-motion` 指定与任务模型匹配的 NPZ 或 W&B 动作资产。
