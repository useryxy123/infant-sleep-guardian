# 婴儿哭声识别模型

这是与 ESP32-S3 主工程隔离的训练目录。当前最终方案是“两阶段识别”：保留召回稳定的婴儿哭声模型，再用一个 12 KB 的成人语音拦截模型降低说话声误报。

## 最终文件

- `models/baby_cry_mfe_int8.tflite`：主哭声模型，34,832 字节。
- `models/speech_veto_int8.tflite`：成人语音拦截模型，12,320 字节。
- `models/feature_config.json`：16 kHz、1 秒、98×40 MFE 输入参数。
- `models/two_stage_deployment_config.json`：两阶段阈值与执行顺序。
- `outputs/final_strengthening_report.md`：数据审计、迭代取舍和最终测试结果。
- `outputs/two_stage_evaluation.json`：机器可读的最终测试指标。
- `outputs/final_public_augmentation_report.md`：2026-07-16 公开数据增强、五类约束训练候选和晋级结论。

两个 int8 模型合计 47,152 字节。主模型和语音拦截器共用同一份 MFE 特征，不需要重复计算声学特征。

## 数据与隔离规则

- Donate-a-Cry：457 条真实婴儿哭声。
- ESC-50：40 条婴儿哭声及 640 条难负样本。
- 新婴儿音频候选集：741 个 WAV 和 148 个 OGG；经指纹审计后排除重复和来源不清样本。
- Mini Speech Commands：8,000 条成人语音，按说话人划分，训练、验证和外部测试之间无说话人交叉。
- `data/external_holdout_manifest.csv` 中的 1,376 个文件在训练期间不可见。
- TUT 事件源新增 160 个审计文件；131 个进入训练/验证，29 个进入物理隔离的新来源外测。
- `data/manifest_augmented.csv` 含 8,176 个文件，`data/public_external_holdout_manifest.csv` 不参与训练和阈值选择。

详细来源和许可说明见 `DATA_SOURCES.md`。

## 完整复现

```powershell
.\.venv\Scripts\python.exe scripts\audit_external_data.py
.\.venv\Scripts\python.exe scripts\build_manifest.py
.\.venv\Scripts\python.exe scripts\prepare_wav.py
.\.venv\Scripts\python.exe scripts\train_model.py --epochs 40 --batch-size 64 --rebuild-features
.\.venv\Scripts\python.exe scripts\validate_tflite.py
.\.venv\Scripts\python.exe scripts\train_speech_veto.py --epochs 25 --batch-size 64
.\.venv\Scripts\python.exe scripts\evaluate_two_stage.py
```

当前最终主模型不是最后一次从头重训的版本。新增数据的三种直接重训/微调方案均在外部哭声测试上退化，因此被归档到 `outputs/`，最终恢复了外部泛化更好的主模型，并只采用通过保守验证的语音拦截器。

2026-07-16 又完成了 TUT 公开数据增强、BCE、focal、冻结 BN 微调、教师一致性和选择性难负样本约束等多轮实验。所有新权重都没有通过原冻结哭声召回门槛。最接近的“原权重 + 增强验证校准”候选保持 25/27 哭声检出，并把时间误报从 38 降至 29，但预设上限为 28，因此正式模型和阈值仍保持不变。详见 `outputs/final_public_augmentation_report.md`。

## 部署逻辑

1. 对每个 1 秒音频窗口计算一次 98×40 MFE。
2. 运行主哭声模型；哭声概率阈值为 0.84。
3. 运行语音拦截器；仅当语音概率达到 0.785 时否决该窗口。
4. 最近 4 个窗口中至少 3 个有效哭声窗口才触发报警。

本模型仅用于辅助看护，不是医疗诊断工具。实际部署前仍需使用项目同款 INMP441 在目标房间做长时间误报测试。
