# 语音大模型权重发布说明

语音模型权重文件为 `QwenPaw-Flash-2B-empathy-v22-home-merged-64cal_W8A8_RK3588_ctx2048.rkllm`，目标平台为 RK3588，量化格式为 W8A8，最大上下文为 2048，文件大小约 2.94 GB。

由于 GitHub 常规仓库不适合存放大模型二进制文件，权重应作为单独的 Release 资产或发布到 ModelScope / Hugging Face。发布前必须完成：

1. 核对 QwenPaw-Flash-2B 基础模型与 RKLLM 运行时的许可证；
2. 在发布页附上原始许可证、署名和本项目 `MODEL_CARD.md`；
3. 上传权重后校验 SHA-256；
4. 不上传校准集、家庭对话、语音录音、绝对路径或任何访问令牌。

当前候选权重的 SHA-256：

`ee552aef2d10aebd56d7321e7c0dd6c4282c193f93b9978d0abda036863af155`

下载后，将权重放在部署设备的本地模型目录，并通过环境变量或本地配置指定路径；不要将权重路径、家庭用户名或设备信息写入仓库。
