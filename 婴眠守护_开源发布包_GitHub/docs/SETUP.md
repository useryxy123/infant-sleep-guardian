# 运行说明

## 固件

在 Arduino IDE 中安装 ESP32 Arduino Core、PubSubClient、Adafruit SSD1306、Adafruit NeoPixel、SHT3x 和 I2S 麦克风相关库。复制 `firmware/config.example.h` 为 `config.h` 并填写本地参数后，编译 `r60abd1_esp32s3.ino`。

## 网页端

网页端可使用任意静态 HTTP 服务运行。云端凭据应在运行时输入或放在服务端环境变量中，不应写入源码或提交到仓库。
