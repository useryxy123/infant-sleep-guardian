# ESP32-S3 多传感器采集与本地推理系统

[![ESP-IDF](https://img.shields.io/badge/ESP--IDF-v6.0-blue)](https://github.com/espressif/esp-idf)
[![Platform](https://img.shields.io/badge/platform-ESP32--S3-orange)](https://www.espressif.com/)
[![License](https://img.shields.io/badge/license-MIT-green)]()

基于 ESP32-S3 的四路传感器采集与本地推理系统。当前版本在板端完成 ToF/MLX 预处理，使用 XNOR 权重二值 CNN 识别睡姿，并用 Random Forest 输出口鼻遮挡/脸部可见性风险；推理 JSON 同时发送到本地 PC 网关和巴法云 MQTT。

---

## 📋 目录

- [系统概述](#-系统概述)
- [硬件配置](#-硬件配置)
- [系统架构](#-系统架构)
- [数据协议](#-数据协议)
- [快速开始](#-快速开始)
- [工具说明](#-工具说明)
- [性能指标](#-性能指标)
- [项目文件](#-项目文件)
- [常见问题](#-常见问题)

---

## 🎯 系统概述

### 主要功能

| 功能 | 说明 |
|------|------|
| **传感器** | 2× MLX90640（红外热成像，24×32）+ 2× MaixSense（ToF 深度，100×100） |
| **本地推理** | 四路逐通道标准化后缩放到 4×32×32；睡姿使用 XNOR-CNN，脸部可见性使用 Random Forest |
| **结果输出** | 本地日志 + TCP 本地 PC 网关 + 巴法云 MQTT |
| **产品串口** | UART0 预留给处理板与网关板通信，产品固件关闭 UART0 控制台日志 |
| **数据校验** | CRC16-CCITT 每包校验，错误率 < 0.01% |
| **交替发送** | 1-2-1-2 严格交替机制，左右画面完美同步 |
| **自动波特率** | 自动检测 MaixSense 传感器波特率（115200/921600） |
| **本地测试网关** | 使用采集上位机的 TCP 9101 接收推理结果并记录人工确认的正确率样本 |
| **上位机** | Python GUI 实时预览 + 数据保存，用于采集训练数据和调试 |
| **跨平台** | Windows / Linux / macOS |

### 版本信息

| 版本 | 日期 | 说明 |
|------|------|------|
| v6.0 | 2026-07-21 | 睡姿三分类由 Random Forest 切换为 XNOR 权重二值 CNN，权重内嵌固件且工作区放入 PSRAM |
| v5.2 | 2026-06-06 | 移除本板 Wi-Fi、MQTT、巴法云 TCP、心跳上传和 USB CDC 原始帧回传，释放 UART0 给网关通信 |
| v5.1 | 2026-06-06 | 加入脸部可见性模型接口，支持双 Random Forest 结果发布 |
| v5.0 | 2026-06-06 | 迁入本地 Random Forest 睡姿推理，只上传 posture 结果 |
| v3.0 | 2026-04-25 | ESP-IDF 6.0 迁移、LAN 回传、前端仪表盘 |
| v2.0 | 2026-02-01 | 统一包格式、CRC 校验、帧解析重构 |
| v1.0 | 2026-01-31 | 初始版本 |

---

## 🔧 硬件配置

### 引脚分配

| 接口 | 引脚 | 设备 |
|------|------|------|
| **I2C** | SDA: GPIO 1, SCL: GPIO 2 | MLX90640 × 2（地址 0x33 / 0x34） |
| **UART1** | TX: GPIO 17, RX: GPIO 18 | MaixSense ToF 传感器 1 |
| **UART2** | TX: GPIO 47, RX: GPIO 48 | MaixSense ToF 传感器 2 |
| **UART0** | 待定 TX/RX | 网关 ESP32 通信，产品固件不输出 console 日志 |
| **GPIO48** | UART2 RX 占用 | 不启用与该引脚冲突的板载 WS2812 |
| **GPIO38** | 避让 | 部分开发板版本可能用于 WS2812，PCB 设计先不占用 |

### 传感器参数

| 参数 | MLX90640 | MaixSense ToF |
|------|----------|---------------|
| 分辨率 | 24 × 32（768 像素） | 100 × 100（10000 像素） |
| 帧率 | 4 FPS | 8 FPS（可调 1–20） |
| 接口 | I2C | UART（921600 baud） |
| 数据 | float32 温度值 | uint8 深度值 |
| 每帧大小 | 3072 字节 | ~10000 字节 |

---

## 🏗 系统架构

```
┌─────────────────────────────────────────────────────┐
│                    ESP32-S3                         │
├─────────────────────────────────────────────────────┤
│  I2C (GPIO 1/2)   │ UART1 (17/18) │ UART2 (47/48)  │
│   ├ MLX90640 #1    │  ├ ToF #1     │  ├ ToF #2      │
│   └ MLX90640 #2    │  └ (921600)   │  └ (921600)    │
├───────────────────┴───────────────┴─────────────────┤
│  ┌──────────────┐  ┌──────────────────────────┐     │
│  │ MLXManager   │  │ MaixSense Frame Parser ×2│     │
│  │ (C++ thread) │  │ (12KB buffer + CRC)      │     │
│  └──────┬───────┘  └──────────┬───────────────┘     │
│         │                     │                      │
│         ▼                     ▼                      │
│  ┌──────────────────────────────────────┐           │
│  │ 帧缓存 + 32x32 缩放 + XNOR/RF 推理  │           │
│  └────┬──────────────┬──────────────────┘           │
│       │              │                               │
│       ▼              ▼                               │
│  ┌──────────┐  ┌──────────┐  ┌──────────────────┐   │
│  │  MLX缓存 │  │  ToF缓存 │  │ UART0 Result Hook│   │
│  │          │  │          │  │ posture JSON     │   │
│  │          │  │          │  │ + face_visibility│   │
│  └────┬─────┘  └────┬─────┘  └────────┬─────────┘   │
└───────┼──────────────┼─────────────────┼─────────────┘
        │              │                  │
        ▼              ▼                  ▼
   ┌─────────┐  ┌─────────┐  ┌──────────────────────┐
   │ PC 上位机│  │ PC 上位机│  │ 网关 ESP32 / 小程序 │
   │  MLX GUI │  │  ToF GUI │  │ 上传、展示和提醒    │
   └─────────┘  └─────────┘  └──────────────────────┘
```

### 数据传输流程

1. **MLX90640** → I2C → MLXManager → 温度帧缓存
2. **MaixSense** → UART → Frame Parser（ESP32 端完成帧边界识别） → 深度帧缓存
3. **本地推理** → 四路逐通道标准化 → 4×32×32 → XNOR-CNN 睡姿分类 + Random Forest 脸部可见性 → 本地结果 JSON（内嵌 `face_visibility`）
4. **结果输出** → `dispatch_inference_result_json()` 同时写日志、发送本地 TCP 网关并上传 MQTT

---

## 📦 数据协议

### 本地推理回传

运行固件会在每次推理后连接本地 PC 网关 `APP_GATEWAY_IP:APP_GATEWAY_PORT`
（默认 `192.168.137.1:9101`），使用与采集固件相同的 CRC TCP 帧发送推理 JSON：

```text
[AA 55] [03] [01] [LEN_L LEN_H] [JSON UTF-8] [CRC_L CRC_H]
```

JSON 包含 `seq`、睡姿类别与置信度、脸部可见性、风险和两个 ToF 的有效状态。
本地网关不可用时板端仍继续推理和 MQTT 上传，并每 2 秒尝试重连。接收、人工标注
和正确率统计方法见
[`../testpro3_collect/README.md`](../testpro3_collect/README.md#posture-accuracy-test)。

所有传感器使用 **统一数据包格式**，详见 [docs/protocol.md](docs/protocol.md)。

### 快速参考

```
[AA 55] [TYPE] [ID] [LEN_L] [LEN_H] [PAYLOAD...] [CRC_L] [CRC_H]
│       │      │    │       │       │            │
│       │      │    │       │       │            └ CRC16-CCITT（小端序）
│       │      │    │       │       └ 传感器数据
│       │      │    │       └ 数据长度高字节
│       │      │    └ 数据长度低字节
│       │      └ 传感器 ID（1 / 2）
│       └ 类型: 0x01 = MLX, 0x02 = ToF
└ 同步头 (0xAA 0x55)
```

---

## 🚀 快速开始

### Arduino IDE 版本（现场调试）

本目录现在同时是 ESP-IDF 工程和 Arduino sketch。用 Arduino IDE 直接打开
`testpro3.ino`，传感器采集、预处理、XNOR-CNN/Random Forest 模型和报警规则与 ESP-IDF
版本共用同一份源码。

发给现场队友时，请同时附上 [`ARDUINO_GUIDE.md`](ARDUINO_GUIDE.md)。该文档包含完整的
安装、板卡设置、接线、烧录和排障步骤。

首次使用：

1. 在 Boards Manager 安装 `esp32 by Espressif Systems` 3.3.10。
2. 在 Library Manager 安装 `PubSubClient` 2.8。
3. 修改 `arduino_config.h` 中的 Wi-Fi、巴法云 UID 和主题。
4. Arduino IDE 的 Tools 菜单按下面设置：

| 选项 | 值 |
|------|----|
| Board | ESP32S3 Dev Module |
| CPU Frequency | 240MHz (WiFi) |
| Flash Size | 16MB (128Mb) |
| Partition Scheme | 16M Flash (3MB APP/9.9MB FATFS) |
| PSRAM | OPI PSRAM |
| Flash Mode | QIO 80MHz |
| USB CDC On Boot | Enabled |
| Core Debug Level | Info |

选择开发板串口后点击 Verify 或 Upload 即可。串口监视器设为 115200 baud；推理结果会以
JSON 写入日志并上传 MQTT。当前代码接线为 I2C GPIO1/2、ToF1 GPIO17/18、ToF2
GPIO47/48。

命令行等价编译命令（用于复现）：

```powershell
arduino-cli compile `
  --fqbn "esp32:esp32:esp32s3:FlashSize=16M,PartitionScheme=app3M_fat9M_16MB,PSRAM=opi,CDCOnBoot=cdc,CPUFreq=240,FlashMode=qio,DebugLevel=info" `
  .
```

### 一键编译烧录

```bash
# 激活 ESP-IDF 6.0 环境（按实际路径调整）
source ~/.espressif/tools/activate_idf_v6.0.sh

# 编译
idf.py build

# 烧录 + 监控
idf.py flash monitor
```

### 结果输出

当前固件不接收 `CFGSET` 配置命令。推理结果由 `dispatch_inference_result_json()`
写入日志，并分别发送本地 PC 网关和巴法云 MQTT。两条网络链路独立重连，某一条失败
不会停止板端推理。

### 运行上位机

```bash
# Python 上位机（USB 可视化）
python3 collectdata_esp32.py

# 本地 USB 可视化仍然保留，用于检查传感器和采集训练数据
```

> 详细指引请参考 [QUICKSTART.md](QUICKSTART.md)。

---

## 🛠 工具说明

| 文件 | 用途 | 依赖 |
|------|------|------|
| `collectdata_esp32.py` | **主上位机**：实时 4 路可视化 + 数据保存 | pyserial, numpy, pillow, tkinter |
| `dispatch_inference_result_json()` | **结果输出钩子**：日志、本地 TCP 网关、巴法云 MQTT | lwIP / MQTT |
| `dashboard.html` | **前端仪表盘**：可视化 + ESP 状态 | 浏览器 |

---

## 📊 性能指标

| 指标 | 值 |
|------|-----|
| MLX 帧率 | 4 FPS × 2（250ms/帧） |
| ToF 帧率 | 8 FPS × 2（125ms/帧） |
| USB 总带宽 | ~160 KB/s |
| USB 利用率 | 15.6% |
| 最大延迟 | <125ms |
| ESP32 CPU | <50% |
| ESP32 内存 | 44% free |
| ESP-IDF 固件大小 | 约 906 KB（XNOR 睡姿模型 + 脸部可见性模型 + 联网回传） |
| XNOR 权重 | 6,435 字节，编译进固件 |
| XNOR 工作区 | 558,092 字节，运行时分配到 OPI PSRAM |
| 数据校验 | CRC16-CCITT，错误率 < 0.01% |

---

## 📁 项目文件

```
testpro3/
├── testpro3.ino                  # Arduino IDE 入口
├── arduino_config.h              # Arduino Wi-Fi/MQTT 现场配置
├── Arduino*.cpp / Arduino*.c     # Arduino 构建包装器，共用 IDF 源码
├── main/                         # ESP32 主程序
│   ├── main.cpp                  # 主逻辑：传感器采集、本地推理、TCP/MQTT 结果输出
│   ├── posture_model.c           # XNOR 睡姿模型适配、softmax 与公共接口
│   ├── posture_model.h           # 模型接口
│   ├── sleep_posture_xnor.c/.h   # XNOR-CNN 纯 C 推理引擎
│   ├── posture_xnor_weights.h    # 内嵌的 6,435 字节二值权重
│   ├── weights_meta.h            # 权重块偏移和尺寸
│   ├── posture_model_raw.h       # 历史 Random Forest 睡姿模型，当前不参与编译
│   ├── face_visibility_model.c    # 脸部可见性 Random Forest 模型封装
│   ├── face_visibility_model.h    # 脸部可见性模型接口
│   ├── face_visibility_model_raw.h# 脸部可见性导出的模型树代码
│   ├── CMakeLists.txt            # 组件编译配置
│   ├── tusb_config.h             # 历史 USB CDC 采数配置，当前产品固件不编译
│   └── usb_descriptors.c         # 历史 USB CDC 描述符，当前产品固件不编译
├── components/
│   └── mlx90640/                 # MLX90640 驱动组件
│       ├── CMakeLists.txt
│       └── src/                  # Melexis 官方 API + 封装层
├── managed_components/           # 当前产品固件不依赖额外组件
│
├── dashboard.html                # 前端仪表盘
├── collectdata_esp32.py          # 上位机（USB 可视化主程序）
│
├── QUICKSTART.md                 # 快速入门指南
├── CHANGELOG.md                  # 完整开发历史
├── docs/
│   └── protocol.md               # 数据协议规范
│
├── CMakeLists.txt                # 项目级 CMake 配置
├── sdkconfig                     # ESP-IDF 配置
├── sdkconfig.defaults            # 默认构建配置
├── partitions.csv                # 4MB app 分区，给本地推理和后续网关通信留空间
└── build/                        # 编译输出
```

---

## ❓ 常见问题

**Q: 找不到 /dev/ttyACM 设备？**
A: 检查 USB 线是否支持数据传输，执行 `dmesg | grep tty` 查看内核消息。

**Q: 上位机显示"无法连接"？**
A: Linux 下可能需要权限：`sudo usermod -aG dialout $USER` 后注销重登录。

**Q: ToF 画面黑屏？**
A: 等待 5–10 秒传感器初始化；检查 ESP32 monitor 日志确认初始化是否成功。

**Q: CRC 校验频繁失败？**
A: 更换高质量 USB 线缆，避免使用延长线或集线器。

**Q: 如何调整传感器帧率？**
A: 修改 `main.cpp` 中 MaixSense 的 AT+FPS 参数（如 `AT+FPS=15\r\n`），MLX 帧率在 `MLXManager.hpp` 中调整。

**Q: 推理结果怎么给网关？**
A: 当前先在 `dispatch_inference_result_json()` 打日志，后续两块 ESP32 的 UART0 帧协议定下来后，把这个函数改成串口发送即可。

---

## 📄 许可证

本项目仅供学习和研究使用。
