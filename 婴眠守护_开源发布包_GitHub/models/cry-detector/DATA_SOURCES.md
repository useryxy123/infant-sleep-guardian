# 数据来源与使用限制

## Donate-a-Cry Corpus

- 来源：https://github.com/gveres/donateacry-corpus
- 使用量：清洗目录中的 457 个 WAV，约 52.7 分钟。
- 许可：Open Database License 1.0 / Database Contents License 1.0。
- 用法：只使用统一的 `cry` 标签，不把上传者填写的哭声原因当作医疗标签。

## ESC-50

- 来源：https://github.com/karolpiczak/ESC-50
- 使用量：40 条 `crying_baby`，以及猫、狗、笑声、咳嗽、呼吸、家电和水声等 16 类共 640 条难负样本。
- 许可：CC BY-NC 3.0，仅限非商业用途。
- 注意：商业化前必须替换该部分数据，或另行取得适用授权。

## Infant cry Dataset 候选集

- 来源：https://www.kaggle.com/datasets/sanmithasadhish/infant-cry-dataset
- 页面声明许可：MIT；底层音频来源没有独立、逐文件的溯源信息，因此仅作为研究基线。
- 下载内容：741 个 WAV、148 个 OGG。
- 审计结果：
  - 457 个 8 kHz PCM 哭声与 Donate-a-Cry 逐采样点完全相同，排除。
  - 40 个哭声 OGG 全部是 ESC-50 的近乎逐采样副本；另有至少 36 个非哭声 OGG 与 ESC-50 重复。
  - 因 OGG 部分混有重复且无法可靠恢复来源分组，148 个 OGG 全部排除。
  - 41 个独立 FLOAT 哭声只进入训练；另一连续录音中的 27 个哭声锁定为外部测试。
  - 216 个婴儿笑声、噪声和静音全部锁定为外部测试，不参与训练或阈值选择。

审计结果保存在 `outputs/external_data_audit.json`。

## Google Mini Speech Commands

- 官方说明：https://www.tensorflow.org/tutorials/audio/simple_audio
- 内容：8,000 个 16 kHz 单声道语音文件，八个英文命令。
- 许可：CC BY 4.0。
- 划分：按文件名中的说话人 ID 分组；1,272 位说话人用于训练，251 位用于验证，227 位只用于外部测试，三者无交叉。
- 用法：训练独立的成人语音拦截器，避免直接重训主哭声模型导致哭声召回下降。

## TUT Rare Sound Events 2017

- 官方来源：https://zenodo.org/records/401395
- 许可：Zenodo 标注为 Other (Non-Commercial)，本项目按非商业研究数据使用。
- 已校验事件源包：639,119,477 字节，MD5 `dc4b7eb77078b4cf1b670c6362679473`。
- 已校验混合包第 1 分卷：1,072,878,357 字节，MD5 `46db5a2a08f51593ffea8e8d47fcb555`。
- 事件源审计：34 个婴儿哭声、65 个玻璃破碎声和 61 个枪声；去重后共 160 个文件。
- 分组切分：训练 110、验证 21、新来源外测 29；新外测清单不进入训练。
- 混合包当前保持隔离：官方说明每类 500 个混合文件中约一半不含目标事件，文件名仍会出现 `babycry`。第 1 分卷没有对应事件清单，不能按文件名生成标签。
- 下载、哈希和审计结果见 `outputs/public_download_report.json` 与 `outputs/public_audio_audit.json`。

## 暂未采用的数据

- InfantCry-DBL：CC BY 4.0，但自动下载接口需要授权，且包含 CryCeleb、在线视频和志愿者录音等多来源内容，使用前仍需逐层核验来源。
- UAC-Butembo：页面与说明中的许可信息不一致，并聚合多个第三方来源，暂不加入默认训练集。
- CryCeleb2023 / ICSD：CryCeleb 元数据可访问，但音频需要授权；本轮未绕过权限、未在自动训练中使用。
