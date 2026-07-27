# 婴眠守护 Infant Sleep Guardian

非接触、隐私友好的婴幼儿睡眠辅助看护与趋势参考原型。

## 项目说明
项目面向家庭短时离视场景，使用毫米波雷达、声音与环境传感器采集状态线索，通过 ESP32-S3、本地声光提醒、网页 Dashboard 和本地语音形成可解释的工程闭环。

**重要边界：本项目不是医疗器械，也不提供医疗诊断。** 心率、呼吸等数据仅用于状态与趋势参考；输入无效、波形不稳定或环境不满足时，应显示“数据不足”，不能据此作出判断。

## 公开内容
- firmware：ESP32-S3 示例固件
- web-dashboard：网页 Dashboard 源码
- hardware：BOM 和接线说明
- docs：架构、数据协议、部署与隐私安全文档

## 快速开始
1. 复制 firmware/config.example.h 为 firmware/config.h，填写自己的 WiFi 与 MQTT 信息。
2. 在 Arduino IDE 安装所需依赖后，编译 firmware/r60abd1_esp32s3.ino。
3. 网页端可使用静态 HTTP 服务运行；不要将云端私钥写入源码或提交到仓库。

## 贡献
采用 MIT License。请勿提交密钥、真实家庭数据、人脸图像、原始音视频或可识别个人的信息。提交前请阅读 [安全说明](SECURITY.md)。
