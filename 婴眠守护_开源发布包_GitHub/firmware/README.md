# 固件配置

1. 将 `config.example.h` 复制为 `config.h`。
2. 在 `config.h` 中填写自己的 WiFi 与 MQTT 参数。
3. 使用 Arduino IDE 打开 `r60abd1_esp32s3.ino`，安装所需库后编译上传。

`config.h` 是本地运行配置，已由 `.gitignore` 忽略，不应提交到仓库。
