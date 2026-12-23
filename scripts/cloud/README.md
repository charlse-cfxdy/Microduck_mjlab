# Microduck 远程训练模板

使用方法见[远程 GPU 训练指南](../../docs/source/training/cloud.rst)。
`train.yaml` 使用本地源码，`train-docker.yaml` 默认拉取上游镜像。
启动前核对目标任务、CUDA 依赖组、参考动作目录、凭据挂载和日志保存路径。
模板包含自动销毁设置，请提前将训练结果保存到持久化存储。
