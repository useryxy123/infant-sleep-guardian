/* main/main.cpp */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <errno.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_log.h"
#include "esp_system.h"
#include "esp_idf_version.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "driver/uart.h"
#include "freertos/semphr.h"
#ifdef ARDUINO
#include <Arduino.h>
#include <WiFi.h>
#include <PubSubClient.h>
#else
#include "mqtt_client.h"
#include "lwip/inet.h"
#include "lwip/sockets.h"
#endif

// 自定义 C++ 库
#ifdef ARDUINO
#include "../MLXManager.hpp"
#else
#include "MLXManager.hpp"
#endif
#include "posture_model.h"

#ifndef FACE_VISIBILITY_MODEL_ENABLED
#ifdef ARDUINO
#define FACE_VISIBILITY_MODEL_ENABLED 1
#else
#define FACE_VISIBILITY_MODEL_ENABLED 0
#endif
#endif

#if FACE_VISIBILITY_MODEL_ENABLED
#include "face_visibility_model.h"
#endif

// ==== 引脚定义 (请根据实际电路修改) ====
// I2C (MLX90640)
// 注意：I2C 初始化在 MLX90640_ESP32_Driver.c 中完成，这里仅作记录
// #define I2C_SDA 1
// #define I2C_SCL 2

// UART 1 (ToF Sensor 1)
#define UART1_TX_PIN 17
#define UART1_RX_PIN 18
#define UART1_PORT   UART_NUM_1

// UART 2 (ToF Sensor 2)
#define UART2_TX_PIN 47
#define UART2_RX_PIN 48
#define UART2_PORT   UART_NUM_2

static const char *TAG = "MAIN";

// Local secrets: copy wifi_secrets.example.h -> wifi_secrets.h (gitignored).
#ifdef ARDUINO
#include "../arduino_config.h"
#else
#include "wifi_secrets.h"
#endif

#ifndef APP_GATEWAY_IP
#define APP_GATEWAY_IP "192.168.137.1"
#endif

#ifndef APP_GATEWAY_PORT
#define APP_GATEWAY_PORT 9101
#endif

const char *WIFI_SSID = APP_WIFI_SSID;
const char *WIFI_PASSWORD = APP_WIFI_PASSWORD;
const char *MQTT_SERVER = APP_MQTT_SERVER;
const uint16_t MQTT_PORT = APP_MQTT_PORT;
const char *MQTT_CLIENT_ID = APP_MQTT_CLIENT_ID;

static const char *MQTT_TOPIC_POSTURE = APP_MQTT_TOPIC_POSTURE;
static const char *GATEWAY_IP = APP_GATEWAY_IP;
static const uint16_t GATEWAY_PORT = APP_GATEWAY_PORT;

#ifdef ARDUINO
static WiFiClient s_wifi_client;
static PubSubClient s_mqtt_client(s_wifi_client);
static int64_t s_last_mqtt_connect_attempt_ms = 0;
static WiFiClient s_gateway_client;
#else
static esp_mqtt_client_handle_t s_mqtt_client = NULL;
static int s_gateway_sock = -1;
#endif
static int64_t s_last_gateway_connect_attempt_ms = 0;
static uint32_t s_gateway_publish_count = 0;
static uint32_t s_gateway_publish_fail_count = 0;
static bool s_wifi_connected = false;
static bool s_wifi_init_started = false;
static bool s_mqtt_connected = false;
static char s_mqtt_uri[96];
static uint32_t s_bemfa_publish_count = 0;
static uint32_t s_bemfa_publish_fail_count = 0;
static bool s_uart_driver_installed[UART_NUM_MAX] = {};

#define TOF_IMAGE_W 100
#define TOF_IMAGE_H 100
#define TOF_IMAGE_BYTES (TOF_IMAGE_W * TOF_IMAGE_H)
#define TOF_META_BYTES 16
#define MLX_SENSOR_W 24
#define MLX_SENSOR_H 32
#define MLX_PIXEL_COUNT (MLX_SENSOR_W * MLX_SENSOR_H)
#define POSTURE_INPUT_W 32
#define POSTURE_INPUT_H 32
#define POSTURE_CHANNEL_FEATURE_COUNT (POSTURE_INPUT_W * POSTURE_INPUT_H)
#define POSTURE_BASE_FEATURE_COUNT (POSTURE_CHANNEL_FEATURE_COUNT * 4)
#define POSTURE_TOF1_INPUT_ROTATE_180 0
#define POSTURE_TOF2_INPUT_ROTATE_180 0
#define POSTURE_MLX1_INPUT_ROTATE_180 0
#define POSTURE_MLX2_INPUT_ROTATE_180 0
#define POSTURE_FRAME_FRESH_MS 1200
#define POSTURE_INFER_INTERVAL_MS 1000

#define TOF_DOMINANT_RATIO_MAX 0.985
#define TOF_ACTIVE_RATIO_MIN 0.02
#define TOF_STD_MIN_SQ 4.0
#define TOF_ACTIVE_DELTA 2
#define POSTURE_PREPROCESS_VERSION "per_channel_standardize_v1"
#define POSTURE_PREPROCESS_STD_FLOOR 1.0

#define PACKET_SYNC1 0xAA
#define PACKET_SYNC2 0x55
#define SENSOR_TYPE_INFERENCE 0x03
#define INFERENCE_SENSOR_ID 0x01

typedef struct {
    uint8_t pixels[TOF_IMAGE_BYTES];
    int64_t ts_ms;
    uint32_t seq;
    bool valid;
} posture_tof_frame_t;

typedef struct {
    float temps[MLX_PIXEL_COUNT];
    int64_t ts_ms;
    uint32_t seq;
    bool valid;
} posture_mlx_frame_t;

static SemaphoreHandle_t s_posture_data_mutex = NULL;
static posture_tof_frame_t s_posture_tof1 = {};
static posture_tof_frame_t s_posture_tof2 = {};
static posture_mlx_frame_t s_posture_mlx1 = {};
static posture_mlx_frame_t s_posture_mlx2 = {};
static uint32_t s_posture_result_count = 0;

static const int TOF_TARGET_BAUDRATE = 921600;
static const uint32_t TOF_COLD_BOOT_SETTLE_MS = 2000;
static const uint32_t TOF_UART_SWITCH_SETTLE_MS = 150;
static const uint32_t TOF_UART_RETRY_GAP_MS = 180;
static const uint32_t TOF_PROBE_TIMEOUT_MS = 700;
static const uint32_t TOF_PROBE_ATTEMPTS_PER_BAUD = 2;
static const uint32_t TOF_CMD_RETRIES = 2;

static const char *TOF_CMD_BAUD_QUERY = "AT+BAUD?\r\n";
static const char *TOF_CMD_DISP_OFF = "AT+DISP=0\r\n";
static const char *TOF_CMD_BAUD_921600 = "AT+BAUD=5\r\n";
static const char *TOF_CMD_ANTIMMI = "AT+ANTIMMI=-1\r\n";
static const char *TOF_CMD_FPS = "AT+FPS=8\r\n";
static const char *TOF_CMD_DISP_ON = "AT+DISP=4\r\n";

// ==========================================================
// WiFi + Bemfa MQTT upload. Credentials are fixed in firmware.
// ==========================================================
#ifdef ARDUINO
static bool ensure_mqtt_connected(void) {
    s_wifi_connected = WiFi.status() == WL_CONNECTED;
    if (!s_wifi_connected) {
        s_mqtt_connected = false;
        return false;
    }
    if (s_mqtt_client.connected()) {
        s_mqtt_connected = true;
        s_mqtt_client.loop();
        return true;
    }

    const int64_t now_ms = esp_timer_get_time() / 1000;
    if (now_ms - s_last_mqtt_connect_attempt_ms < 3000) {
        s_mqtt_connected = false;
        return false;
    }
    s_last_mqtt_connect_attempt_ms = now_ms;
    ESP_LOGI(TAG, "Connecting MQTT to %s:%u", MQTT_SERVER, (unsigned)MQTT_PORT);
    s_mqtt_connected = s_mqtt_client.connect(MQTT_CLIENT_ID);
    if (s_mqtt_connected) {
        s_mqtt_client.subscribe(MQTT_TOPIC_POSTURE);
        ESP_LOGI(TAG, "MQTT connected");
    } else {
        ESP_LOGW(TAG, "MQTT connect failed, state=%d", s_mqtt_client.state());
    }
    return s_mqtt_connected;
}

static bool bemfa_publish_json(const char *topic, const char *json_buf) {
    if (topic == NULL || topic[0] == '\0' || json_buf == NULL || json_buf[0] == '\0' ||
        !ensure_mqtt_connected()) {
        return false;
    }

    char up_topic[80];
    snprintf(up_topic, sizeof(up_topic), "%s/up", topic);
    const bool ok = s_mqtt_client.publish(up_topic, json_buf, false);
    s_bemfa_publish_count++;
    if (!ok) {
        s_bemfa_publish_fail_count++;
        ESP_LOGW(TAG, "Bemfa MQTT publish failed: topic=%s len=%u failures=%u",
                 up_topic, (unsigned)strlen(json_buf), (unsigned)s_bemfa_publish_fail_count);
    } else if (s_bemfa_publish_count <= 4 || (s_bemfa_publish_count % 20) == 0) {
        ESP_LOGI(TAG, "Bemfa MQTT publish OK: topic=%s len=%u count=%u",
                 up_topic, (unsigned)strlen(json_buf), (unsigned)s_bemfa_publish_count);
    }
    s_mqtt_client.loop();
    return ok;
}

static void init_wifi_and_mqtt(void) {
    if (s_wifi_init_started) {
        return;
    }
    s_wifi_init_started = true;

    WiFi.mode(WIFI_STA);
    WiFi.setSleep(false);
    WiFi.setAutoReconnect(true);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    s_mqtt_client.setServer(MQTT_SERVER, MQTT_PORT);
    s_mqtt_client.setBufferSize(384);
    ESP_LOGI(TAG, "WiFi+MQTT init done, SSID=%s, MQTT=%s:%u",
             WIFI_SSID, MQTT_SERVER, (unsigned)MQTT_PORT);
}
#else
static void copy_wifi_sta_field(uint8_t *dst, size_t dst_len, const char *src) {
    if (dst == NULL || dst_len == 0) return;
    memset(dst, 0, dst_len);
    if (src == NULL) return;
    size_t src_len = strnlen(src, dst_len);
    memcpy(dst, src, src_len);
}

static bool bemfa_publish_json(const char *topic, const char *json_buf) {
    if (!s_wifi_connected || !s_mqtt_connected || s_mqtt_client == NULL ||
        topic == NULL || topic[0] == '\0' ||
        json_buf == NULL || json_buf[0] == '\0') {
        return false;
    }

    char up_topic[80];
    snprintf(up_topic, sizeof(up_topic), "%s/up", topic);
    int msg_id = esp_mqtt_client_publish(s_mqtt_client, up_topic, json_buf, 0, 0, 0);
    bool ok = msg_id != -1;

    s_bemfa_publish_count++;
    if (!ok) {
        s_bemfa_publish_fail_count++;
        ESP_LOGW(TAG, "Bemfa MQTT publish failed: topic=%s len=%u failures=%u",
                 up_topic,
                 (unsigned)strlen(json_buf),
                 (unsigned)s_bemfa_publish_fail_count);
    } else if (s_bemfa_publish_count <= 4 || (s_bemfa_publish_count % 20) == 0) {
        ESP_LOGI(TAG, "Bemfa MQTT publish OK: topic=%s len=%u count=%u",
                 up_topic,
                 (unsigned)strlen(json_buf),
                 (unsigned)s_bemfa_publish_count);
    }

    return ok;
}

static esp_err_t mqtt_event_handler_cb(esp_mqtt_event_handle_t event) {
    switch (event->event_id) {
        case MQTT_EVENT_CONNECTED:
            s_mqtt_connected = true;
            ESP_LOGI(TAG, "MQTT connected to %s", MQTT_SERVER);
            esp_mqtt_client_subscribe(s_mqtt_client, MQTT_TOPIC_POSTURE, 0);
            break;
        case MQTT_EVENT_DISCONNECTED:
            s_mqtt_connected = false;
            ESP_LOGW(TAG, "MQTT disconnected, auto-reconnect is enabled");
            break;
        case MQTT_EVENT_DATA:
            ESP_LOGI(TAG, "MQTT data: topic=%.*s len=%d",
                     event->topic_len, event->topic, event->data_len);
            break;
        case MQTT_EVENT_ERROR:
            ESP_LOGE(TAG, "MQTT error");
            break;
        default:
            break;
    }
    return ESP_OK;
}

static void mqtt_event_handler(void *handler_args, esp_event_base_t base,
                               int32_t event_id, void *event_data) {
    (void)handler_args;
    (void)base;
    (void)event_id;
    mqtt_event_handler_cb((esp_mqtt_event_handle_t)event_data);
}

static void mqtt_app_start(void) {
    if (s_mqtt_client != NULL) return;

    esp_mqtt_client_config_t mqtt_cfg = {};
    snprintf(s_mqtt_uri, sizeof(s_mqtt_uri), "mqtt://%s:%u",
             MQTT_SERVER, (unsigned)MQTT_PORT);
    mqtt_cfg.broker.address.uri = s_mqtt_uri;
    mqtt_cfg.credentials.client_id = MQTT_CLIENT_ID;
    mqtt_cfg.session.keepalive = 60;
    mqtt_cfg.network.reconnect_timeout_ms = 3000;

    s_mqtt_client = esp_mqtt_client_init(&mqtt_cfg);
    if (s_mqtt_client == NULL) {
        ESP_LOGE(TAG, "Failed to create MQTT client");
        return;
    }

    ESP_ERROR_CHECK(esp_mqtt_client_register_event(s_mqtt_client, MQTT_EVENT_ANY, mqtt_event_handler, NULL));
    esp_err_t ret = esp_mqtt_client_start(s_mqtt_client);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Failed to start MQTT client: %s", esp_err_to_name(ret));
    } else {
        ESP_LOGI(TAG, "MQTT client started, target=%s, client_id=***", s_mqtt_uri);
    }
}

static void wifi_event_handler(void *arg, esp_event_base_t event_base, int32_t event_id, void *event_data) {
    (void)arg;
    if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
        return;
    }
    if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_DISCONNECTED) {
        s_wifi_connected = false;
        s_mqtt_connected = false;
        ESP_LOGW(TAG, "WiFi disconnected, reconnecting...");
        esp_wifi_connect();
        return;
    }
    if (event_base == IP_EVENT && event_id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *event = (ip_event_got_ip_t *)event_data;
        s_wifi_connected = true;
        ESP_LOGI(TAG, "WiFi connected, IP=" IPSTR, IP2STR(&event->ip_info.ip));
        mqtt_app_start();
        return;
    }
}

static void init_wifi_and_mqtt(void) {
    if (s_wifi_init_started) {
        return;
    }
    s_wifi_init_started = true;

    ESP_ERROR_CHECK(esp_netif_init());
    esp_err_t loop_ret = esp_event_loop_create_default();
    if (loop_ret != ESP_OK && loop_ret != ESP_ERR_INVALID_STATE) {
        ESP_ERROR_CHECK(loop_ret);
    }

    esp_netif_create_default_wifi_sta();

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    cfg.nvs_enable = false;
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, &wifi_event_handler, NULL));
    ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, &wifi_event_handler, NULL));

    wifi_config_t wifi_config = {};
    copy_wifi_sta_field(wifi_config.sta.ssid, sizeof(wifi_config.sta.ssid), WIFI_SSID);
    copy_wifi_sta_field(wifi_config.sta.password, sizeof(wifi_config.sta.password), WIFI_PASSWORD);

    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wifi_config));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));

    ESP_LOGI(TAG, "WiFi+MQTT init done, SSID=%s, MQTT=%s:%u, WiFi NVS disabled",
             WIFI_SSID, MQTT_SERVER, (unsigned)MQTT_PORT);
}
#endif

// ==========================================================
// Local PC gateway inference uplink. Uses the same framed TCP protocol as the
// collection firmware: AA 55 type id len_l len_h payload crc_l crc_h.
// ==========================================================
static uint16_t gateway_crc16_ccitt(const uint8_t *data, size_t len) {
    uint16_t crc = 0xFFFF;
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint16_t)data[i] << 8;
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021) : (uint16_t)(crc << 1);
        }
    }
    return crc;
}

static bool gateway_configured(void) {
    return GATEWAY_IP != NULL && GATEWAY_IP[0] != '\0' && GATEWAY_PORT != 0;
}

#ifdef ARDUINO
static void gateway_close(void) {
    s_gateway_client.stop();
}

static bool gateway_send_all(const uint8_t *data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        size_t n = s_gateway_client.write(data + sent, len - sent);
        if (n == 0) return false;
        sent += n;
    }
    return true;
}

static bool gateway_connect(void) {
    if (!gateway_configured() || WiFi.status() != WL_CONNECTED) return false;
    if (s_gateway_client.connected()) return true;

    const int64_t now_ms = esp_timer_get_time() / 1000;
    if (now_ms - s_last_gateway_connect_attempt_ms < 2000) return false;
    s_last_gateway_connect_attempt_ms = now_ms;
    gateway_close();
    ESP_LOGI(TAG, "Local gateway connecting to %s:%u", GATEWAY_IP, (unsigned)GATEWAY_PORT);
    if (!s_gateway_client.connect(GATEWAY_IP, GATEWAY_PORT, 600)) {
        ESP_LOGW(TAG, "Local gateway connect failed");
        return false;
    }
    s_gateway_client.setNoDelay(true);
    ESP_LOGI(TAG, "Local gateway connected");
    return true;
}
#else
static void gateway_close(void) {
    if (s_gateway_sock >= 0) {
        close(s_gateway_sock);
        s_gateway_sock = -1;
    }
}

static bool gateway_send_all(const uint8_t *data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        int n = send(s_gateway_sock, data + sent, len - sent, 0);
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

static bool gateway_connect(void) {
    if (!gateway_configured() || !s_wifi_connected) return false;
    if (s_gateway_sock >= 0) return true;

    const int64_t now_ms = esp_timer_get_time() / 1000;
    if (now_ms - s_last_gateway_connect_attempt_ms < 2000) return false;
    s_last_gateway_connect_attempt_ms = now_ms;
    ESP_LOGI(TAG, "Local gateway connecting to %s:%u", GATEWAY_IP, (unsigned)GATEWAY_PORT);

    int sock = socket(AF_INET, SOCK_STREAM, IPPROTO_IP);
    if (sock < 0) return false;
    struct timeval timeout = {};
    timeout.tv_usec = 600000;
    setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));

    struct sockaddr_in dest = {};
    dest.sin_family = AF_INET;
    dest.sin_port = htons(GATEWAY_PORT);
    if (inet_pton(AF_INET, GATEWAY_IP, &dest.sin_addr) != 1 ||
        connect(sock, (struct sockaddr *)&dest, sizeof(dest)) != 0) {
        ESP_LOGW(TAG, "Local gateway connect failed, errno=%d", errno);
        close(sock);
        return false;
    }
    s_gateway_sock = sock;
    ESP_LOGI(TAG, "Local gateway connected");
    return true;
}
#endif

static bool gateway_publish_json(const char *json_buf) {
    if (json_buf == NULL || json_buf[0] == '\0' || !gateway_connect()) {
        s_gateway_publish_fail_count++;
        return false;
    }
    const size_t payload_len = strlen(json_buf);
    if (payload_len > UINT16_MAX) return false;

    const uint16_t crc = gateway_crc16_ccitt((const uint8_t *)json_buf, payload_len);
    const uint8_t header[6] = {
        PACKET_SYNC1, PACKET_SYNC2, SENSOR_TYPE_INFERENCE, INFERENCE_SENSOR_ID,
        (uint8_t)(payload_len & 0xFF), (uint8_t)((payload_len >> 8) & 0xFF),
    };
    const uint8_t crc_bytes[2] = {(uint8_t)(crc & 0xFF), (uint8_t)(crc >> 8)};
    bool ok = gateway_send_all(header, sizeof(header)) &&
              gateway_send_all((const uint8_t *)json_buf, payload_len) &&
              gateway_send_all(crc_bytes, sizeof(crc_bytes));
    if (!ok) {
        s_gateway_publish_fail_count++;
        gateway_close();
        ESP_LOGW(TAG, "Local gateway inference send failed, failures=%u",
                 (unsigned)s_gateway_publish_fail_count);
        return false;
    }
    s_gateway_publish_count++;
    if (s_gateway_publish_count <= 4 || (s_gateway_publish_count % 20) == 0) {
        ESP_LOGI(TAG, "Local gateway inference send OK, count=%u", (unsigned)s_gateway_publish_count);
    }
    return true;
}

// ==========================================================
// Posture inference: cache latest sensor frames and run RF locally.
// ==========================================================
static int64_t posture_now_ms(void) {
    return esp_timer_get_time() / 1000;
}

static bool maixsense_image_ptr(const uint8_t *frame, uint16_t frame_len, const uint8_t **image_out) {
    if (frame == NULL || image_out == NULL || frame_len < 6) return false;
    if (frame[0] != 0x00 || frame[1] != 0xFF || frame[frame_len - 1] != 0xDD) return false;

    uint16_t data_len = (uint16_t)frame[2] | ((uint16_t)frame[3] << 8);
    uint32_t expected_len = 2 + 2 + (uint32_t)data_len + 1 + 1;
    if (expected_len != frame_len || data_len < (TOF_META_BYTES + TOF_IMAGE_BYTES)) {
        return false;
    }

    *image_out = frame + 4 + TOF_META_BYTES;
    return true;
}

static void posture_update_tof_frame(uint8_t src_id, const uint8_t *frame, uint16_t frame_len) {
    const uint8_t *image = NULL;
    if (!maixsense_image_ptr(frame, frame_len, &image) || s_posture_data_mutex == NULL) {
        return;
    }

    if (xSemaphoreTake(s_posture_data_mutex, pdMS_TO_TICKS(5)) != pdTRUE) {
        return;
    }

    posture_tof_frame_t *dst = (src_id == 1) ? &s_posture_tof1 : &s_posture_tof2;
    memcpy(dst->pixels, image, TOF_IMAGE_BYTES);
    dst->ts_ms = posture_now_ms();
    dst->seq++;
    dst->valid = true;
    xSemaphoreGive(s_posture_data_mutex);
}

static void posture_update_mlx_frames(const float *temps1, const float *temps2) {
    if (temps1 == NULL || temps2 == NULL || s_posture_data_mutex == NULL) {
        return;
    }

    if (xSemaphoreTake(s_posture_data_mutex, pdMS_TO_TICKS(5)) != pdTRUE) {
        return;
    }

    memcpy(s_posture_mlx1.temps, temps1, sizeof(s_posture_mlx1.temps));
    s_posture_mlx1.ts_ms = posture_now_ms();
    s_posture_mlx1.seq++;
    s_posture_mlx1.valid = true;

    memcpy(s_posture_mlx2.temps, temps2, sizeof(s_posture_mlx2.temps));
    s_posture_mlx2.ts_ms = s_posture_mlx1.ts_ms;
    s_posture_mlx2.seq++;
    s_posture_mlx2.valid = true;

    xSemaphoreGive(s_posture_data_mutex);
}

static void resize_axis(int src_len, int dst_len, int dst_idx, int *i0, int *i1, double *w) {
    double src_pos = ((double)dst_idx + 0.5) * (double)src_len / (double)dst_len - 0.5;
    if (src_pos < 0.0) {
        src_pos = 0.0;
    }

    int low = (int)src_pos;
    int high = low + 1;
    if (high >= src_len) {
        high = src_len - 1;
    }
    if (low >= src_len) {
        low = src_len - 1;
    }

    *i0 = low;
    *i1 = high;
    *w = src_pos - (double)low;
}

static int feature_pixel_index(int offset, int x, int y, bool rotate_180) {
    if (rotate_180) {
        x = POSTURE_INPUT_W - 1 - x;
        y = POSTURE_INPUT_H - 1 - y;
    }
    return offset + y * POSTURE_INPUT_W + x;
}

static void channel_stats_u8(const uint8_t *src, size_t count, double *mean, double *scale) {
    double sum = 0.0;
    double sum_sq = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double value = (double)src[i];
        sum += value;
        sum_sq += value * value;
    }
    const double n = (double)count;
    const double average = n > 0.0 ? sum / n : 0.0;
    double variance = n > 0.0 ? (sum_sq / n) - (average * average) : 0.0;
    if (variance < 0.0) {
        variance = 0.0;
    }
    double stddev = sqrt(variance);
    if (!isfinite(stddev) || stddev < POSTURE_PREPROCESS_STD_FLOOR) {
        stddev = POSTURE_PREPROCESS_STD_FLOOR;
    }
    *mean = isfinite(average) ? average : 0.0;
    *scale = stddev;
}

static float sanitize_mlx_temp(float value) {
    if (!isfinite(value)) {
        value = 20.0f;
    }
    if (value < -40.0f) {
        value = -40.0f;
    } else if (value > 125.0f) {
        value = 125.0f;
    }
    return value;
}

static void channel_stats_mlx(const float *src, size_t count, double *mean, double *scale) {
    double sum = 0.0;
    double sum_sq = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double value = (double)sanitize_mlx_temp(src[i]);
        sum += value;
        sum_sq += value * value;
    }
    const double n = (double)count;
    const double average = n > 0.0 ? sum / n : 20.0;
    double variance = n > 0.0 ? (sum_sq / n) - (average * average) : 0.0;
    if (variance < 0.0) {
        variance = 0.0;
    }
    double stddev = sqrt(variance);
    if (!isfinite(stddev) || stddev < POSTURE_PREPROCESS_STD_FLOOR) {
        stddev = POSTURE_PREPROCESS_STD_FLOOR;
    }
    *mean = isfinite(average) ? average : 20.0;
    *scale = stddev;
}

static bool tof_frame_looks_usable(const uint8_t *src) {
    uint32_t hist[256] = {};
    uint64_t sum = 0;
    uint64_t sum_sq = 0;

    for (int i = 0; i < TOF_IMAGE_BYTES; ++i) {
        uint8_t v = src[i];
        hist[v]++;
        sum += v;
        sum_sq += (uint32_t)v * (uint32_t)v;
    }

    int mode = 0;
    uint32_t mode_count = hist[0];
    for (int i = 1; i < 256; ++i) {
        if (hist[i] > mode_count) {
            mode = i;
            mode_count = hist[i];
        }
    }

    uint32_t active_count = 0;
    for (int i = 0; i < TOF_IMAGE_BYTES; ++i) {
        int delta = (int)src[i] - mode;
        if (delta < 0) {
            delta = -delta;
        }
        if (delta > TOF_ACTIVE_DELTA) {
            active_count++;
        }
    }

    double n = (double)TOF_IMAGE_BYTES;
    double mean = (double)sum / n;
    double variance = (double)sum_sq / n - mean * mean;
    double dominant_ratio = (double)mode_count / n;
    double active_ratio = (double)active_count / n;

    return dominant_ratio < TOF_DOMINANT_RATIO_MAX &&
           active_ratio > TOF_ACTIVE_RATIO_MIN &&
           variance > TOF_STD_MIN_SQ;
}

static void resize_tof_to_features(const uint8_t *src,
                                   double *features,
                                   int offset,
                                   bool usable,
                                   bool rotate_180) {
    if (!usable) {
        memset(features + offset, 0, POSTURE_CHANNEL_FEATURE_COUNT * sizeof(features[0]));
        return;
    }

    double mean = 0.0;
    double scale = POSTURE_PREPROCESS_STD_FLOOR;
    channel_stats_u8(src, TOF_IMAGE_BYTES, &mean, &scale);

    for (int y = 0; y < POSTURE_INPUT_H; ++y) {
        int y0 = 0;
        int y1 = 0;
        double wy = 0.0;
        resize_axis(TOF_IMAGE_H, POSTURE_INPUT_H, y, &y0, &y1, &wy);

        for (int x = 0; x < POSTURE_INPUT_W; ++x) {
            int x0 = 0;
            int x1 = 0;
            double wx = 0.0;
            resize_axis(TOF_IMAGE_W, POSTURE_INPUT_W, x, &x0, &x1, &wx);

            double v00 = src[y0 * TOF_IMAGE_W + x0];
            double v01 = src[y0 * TOF_IMAGE_W + x1];
            double v10 = src[y1 * TOF_IMAGE_W + x0];
            double v11 = src[y1 * TOF_IMAGE_W + x1];
            double top = v00 + (v01 - v00) * wx;
            double bottom = v10 + (v11 - v10) * wx;
            features[feature_pixel_index(offset, x, y, rotate_180)] =
                ((top + (bottom - top) * wy) - mean) / scale;
        }
    }
}

static void resize_mlx_to_features(const float *src,
                                   double *features,
                                   int offset,
                                   bool rotate_180) {
    double mean = 20.0;
    double scale = POSTURE_PREPROCESS_STD_FLOOR;
    channel_stats_mlx(src, MLX_PIXEL_COUNT, &mean, &scale);

    for (int y = 0; y < POSTURE_INPUT_H; ++y) {
        int y0 = 0;
        int y1 = 0;
        double wy = 0.0;
        resize_axis(MLX_SENSOR_H, POSTURE_INPUT_H, y, &y0, &y1, &wy);

        for (int x = 0; x < POSTURE_INPUT_W; ++x) {
            int x0 = 0;
            int x1 = 0;
            double wx = 0.0;
            resize_axis(MLX_SENSOR_W, POSTURE_INPUT_W, x, &x0, &x1, &wx);

            double v00 = sanitize_mlx_temp(src[y0 * MLX_SENSOR_W + x0]);
            double v01 = sanitize_mlx_temp(src[y0 * MLX_SENSOR_W + x1]);
            double v10 = sanitize_mlx_temp(src[y1 * MLX_SENSOR_W + x0]);
            double v11 = sanitize_mlx_temp(src[y1 * MLX_SENSOR_W + x1]);
            double top = v00 + (v01 - v00) * wx;
            double bottom = v10 + (v11 - v10) * wx;
            features[feature_pixel_index(offset, x, y, rotate_180)] =
                ((top + (bottom - top) * wy) - mean) / scale;
        }
    }
}

static void set_tof_quality_features(double *features, bool tof1_ok, bool tof2_ok) {
    if (POSTURE_MODEL_FEATURE_COUNT > POSTURE_BASE_FEATURE_COUNT) {
        features[POSTURE_BASE_FEATURE_COUNT] = tof1_ok ? 1.0 : 0.0;
    }
    if (POSTURE_MODEL_FEATURE_COUNT > POSTURE_BASE_FEATURE_COUNT + 1) {
        features[POSTURE_BASE_FEATURE_COUNT + 1] = tof2_ok ? 1.0 : 0.0;
    }
}

static bool posture_frames_are_fresh(const posture_tof_frame_t *tof1,
                                     const posture_tof_frame_t *tof2,
                                     const posture_mlx_frame_t *mlx1,
                                     const posture_mlx_frame_t *mlx2,
                                     int64_t now_ms) {
    if (!tof1->valid || !tof2->valid || !mlx1->valid || !mlx2->valid) {
        return false;
    }

    int64_t oldest = tof1->ts_ms;
    int64_t newest = tof1->ts_ms;
    const int64_t ts_values[] = {tof2->ts_ms, mlx1->ts_ms, mlx2->ts_ms};
    for (size_t i = 0; i < sizeof(ts_values) / sizeof(ts_values[0]); ++i) {
        if (ts_values[i] < oldest) oldest = ts_values[i];
        if (ts_values[i] > newest) newest = ts_values[i];
    }

    return (now_ms - oldest) <= POSTURE_FRAME_FRESH_MS &&
           (newest - oldest) <= POSTURE_FRAME_FRESH_MS;
}

static void dispatch_inference_result_json(const char *json_buf) {
    bool gateway_ok = gateway_publish_json(json_buf);
    bool mqtt_ok = bemfa_publish_json(MQTT_TOPIC_POSTURE, json_buf);
    if (!gateway_ok) {
        ESP_LOGW(TAG, "Posture result not sent to local gateway yet");
    }
    if (!mqtt_ok) {
        ESP_LOGW(TAG, "Posture result not uploaded yet; WiFi/MQTT may still be connecting");
    }
    ESP_LOGI(TAG, "Inference JSON: %s", json_buf);
}

static void posture_inference_task(void *pvParameters) {
    (void)pvParameters;

    if (!posture_model_init()) {
        ESP_LOGE(TAG, "Posture inference disabled: XNOR model or PSRAM workspace initialization failed");
        vTaskDelete(NULL);
        return;
    }

    bool face_model_runtime_enabled = false;
#if FACE_VISIBILITY_MODEL_ENABLED
    face_model_runtime_enabled = FACE_VISIBILITY_MODEL_FEATURE_COUNT == POSTURE_MODEL_FEATURE_COUNT;
    if (!face_model_runtime_enabled) {
        ESP_LOGE(TAG, "Face visibility model feature count mismatch: posture=%d face=%d; using face_not_visible placeholder",
                 POSTURE_MODEL_FEATURE_COUNT, FACE_VISIBILITY_MODEL_FEATURE_COUNT);
    }
#endif

    double *features = (double *)heap_caps_malloc(
        POSTURE_MODEL_FEATURE_COUNT * sizeof(double),
        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (features == NULL) {
        features = (double *)malloc(POSTURE_MODEL_FEATURE_COUNT * sizeof(double));
    }
    if (features == NULL) {
        ESP_LOGE(TAG, "Posture inference disabled: feature buffer allocation failed");
        vTaskDelete(NULL);
        return;
    }

    static posture_tof_frame_t snap_tof1 = {};
    static posture_tof_frame_t snap_tof2 = {};
    static posture_mlx_frame_t snap_mlx1 = {};
    static posture_mlx_frame_t snap_mlx2 = {};
    int64_t last_wait_log_ms = 0;

    ESP_LOGI(TAG,
             "Posture inference task started, backend=%s, preprocess=%s, Bemfa MQTT upload enabled, face visibility=%s, rotate_180=[tof1:%d,tof2:%d,mlx1:%d,mlx2:%d], feature_count=%d",
             POSTURE_MODEL_BACKEND,
             POSTURE_PREPROCESS_VERSION,
             face_model_runtime_enabled ? "model" : "placeholder_not_visible",
             POSTURE_TOF1_INPUT_ROTATE_180,
             POSTURE_TOF2_INPUT_ROTATE_180,
             POSTURE_MLX1_INPUT_ROTATE_180,
             POSTURE_MLX2_INPUT_ROTATE_180,
             POSTURE_MODEL_FEATURE_COUNT);

    while (1) {
        bool have_snapshot = false;
        if (s_posture_data_mutex != NULL &&
            xSemaphoreTake(s_posture_data_mutex, pdMS_TO_TICKS(50)) == pdTRUE) {
            memcpy(&snap_tof1, &s_posture_tof1, sizeof(snap_tof1));
            memcpy(&snap_tof2, &s_posture_tof2, sizeof(snap_tof2));
            memcpy(&snap_mlx1, &s_posture_mlx1, sizeof(snap_mlx1));
            memcpy(&snap_mlx2, &s_posture_mlx2, sizeof(snap_mlx2));
            xSemaphoreGive(s_posture_data_mutex);
            have_snapshot = true;
        }

        int64_t now = posture_now_ms();
        if (!have_snapshot || !posture_frames_are_fresh(&snap_tof1, &snap_tof2, &snap_mlx1, &snap_mlx2, now)) {
            if (now - last_wait_log_ms > 10000) {
                ESP_LOGW(TAG,
                         "Posture waiting for fresh frames: tof1=%d tof2=%d mlx1=%d mlx2=%d age_ms=[%lld,%lld,%lld,%lld]",
                         snap_tof1.valid, snap_tof2.valid, snap_mlx1.valid, snap_mlx2.valid,
                         (long long)(now - snap_tof1.ts_ms),
                         (long long)(now - snap_tof2.ts_ms),
                         (long long)(now - snap_mlx1.ts_ms),
                         (long long)(now - snap_mlx2.ts_ms));
                last_wait_log_ms = now;
            }
            vTaskDelay(pdMS_TO_TICKS(POSTURE_INFER_INTERVAL_MS));
            continue;
        }

        memset(features, 0, POSTURE_MODEL_FEATURE_COUNT * sizeof(features[0]));
        bool tof1_ok = tof_frame_looks_usable(snap_tof1.pixels);
        bool tof2_ok = tof_frame_looks_usable(snap_tof2.pixels);

        resize_tof_to_features(snap_tof1.pixels, features, 0, tof1_ok,
                               POSTURE_TOF1_INPUT_ROTATE_180 != 0);
        resize_tof_to_features(snap_tof2.pixels, features, POSTURE_CHANNEL_FEATURE_COUNT, tof2_ok,
                               POSTURE_TOF2_INPUT_ROTATE_180 != 0);
        resize_mlx_to_features(snap_mlx1.temps, features, POSTURE_CHANNEL_FEATURE_COUNT * 2,
                               POSTURE_MLX1_INPUT_ROTATE_180 != 0);
        resize_mlx_to_features(snap_mlx2.temps, features, POSTURE_CHANNEL_FEATURE_COUNT * 3,
                               POSTURE_MLX2_INPUT_ROTATE_180 != 0);
        set_tof_quality_features(features, tof1_ok, tof2_ok);

        double probs[POSTURE_MODEL_CLASS_COUNT] = {};
        int64_t infer_start_us = esp_timer_get_time();
        int class_idx = posture_model_predict(features, probs);
        int64_t posture_infer_ms = (esp_timer_get_time() - infer_start_us) / 1000;
        const char *class_name = posture_model_class_name(class_idx);
        double confidence = probs[class_idx];

        const char *face_status = "placeholder";
        const char *face_class_name = "face_not_visible";
        double face_confidence = 1.0;
        int64_t face_infer_ms = 0;

#if FACE_VISIBILITY_MODEL_ENABLED
        if (face_model_runtime_enabled) {
            double face_probs[FACE_VISIBILITY_MODEL_CLASS_COUNT] = {};
            int64_t face_infer_start_us = esp_timer_get_time();
            int face_class_idx = face_visibility_model_predict(features, face_probs);
            face_infer_ms = (esp_timer_get_time() - face_infer_start_us) / 1000;
            face_class_name = face_visibility_model_class_name(face_class_idx);
            face_confidence = face_probs[face_class_idx];
            face_status = "model";
        }
#endif

        const bool alarm_risk = strcmp(class_name, "prone") == 0 ||
                                (face_model_runtime_enabled && strcmp(face_class_name, "face_not_visible") == 0);
        const char *risk_name = alarm_risk ? "alarm" : "normal";
        char json_buf[320];
        uint32_t result_seq = s_posture_result_count + 1;
        snprintf(json_buf, sizeof(json_buf),
                 "{\"seq\":%u,\"class\":\"%s\",\"confidence\":%.2f,"
                 "\"face_visibility\":{\"class\":\"%s\",\"confidence\":%.2f},"
                 "\"risk\":\"%s\",\"tof_ok\":[%s,%s]}",
                 (unsigned)result_seq,
                 class_name,
                 confidence,
                 face_class_name,
                 face_confidence,
                 risk_name,
                 tof1_ok ? "true" : "false",
                 tof2_ok ? "true" : "false");

        dispatch_inference_result_json(json_buf);
        s_posture_result_count = result_seq;
        ESP_LOGI(TAG, "Inference result #%u: posture=%s %.3f face=%s/%s %.3f risk=%s tof_ok=%d/%d infer=%lld/%lldms",
                 (unsigned)s_posture_result_count,
                 class_name,
                 confidence,
                 face_status,
                 face_class_name,
                 face_confidence,
                 risk_name,
                 tof1_ok,
                 tof2_ok,
                 (long long)posture_infer_ms,
                 (long long)face_infer_ms);

        vTaskDelay(pdMS_TO_TICKS(POSTURE_INFER_INTERVAL_MS));
    }
}

// ==========================================================
// 任务 1: ToF 传感器数据接收 (单任务处理 UART1/2)
// ESP32 主动接收 UART 数据，解析后写入本地推理帧缓存。
// ==========================================================
struct TofStreamParams {
    uart_port_t uart_num; // 物理串口编号
    uint8_t src_id;       // ToF 数据来源 ID
};

static const TofStreamParams s_tof_params[] = {
    { .uart_num = UART1_PORT, .src_id = 1 },
    { .uart_num = UART2_PORT, .src_id = 2 },
};

static void handle_tof_payload(uint8_t src_id, const uint8_t *payload, uint16_t len) {
    posture_update_tof_frame(src_id, payload, len);
}

// MaixSense帧解析器
typedef struct {
    uint8_t buffer[12000];  // 缓冲区 (留余量)
    uint32_t buffer_len;    // 当前缓冲区长度
    uint32_t frames_parsed; // 统计解析的帧数
} MaixSenseFrameParser;

// 查找并解析完整帧
// 返回: 找到的帧长度 (10002字节), 或 0 表示未找到完整帧
static uint32_t parse_maixsense_frame(MaixSenseFrameParser *parser, uint8_t *frame_out) {
    // MaixSense 帧格式: [00 FF] [LEN_L LEN_H] [DATA...] [CHECKSUM] [DD]
    
    // 查找帧头 0x00 0xFF
    for (uint32_t i = 0; i < parser->buffer_len - 1; i++) {
        if (parser->buffer[i] == 0x00 && parser->buffer[i + 1] == 0xFF) {
            // 找到帧头，检查是否有足够数据读取长度字段
            if (i + 4 > parser->buffer_len) {
                // 数据不足以读取长度，移除帧头之前的数据
                if (i > 0) {
                    uint32_t remaining = parser->buffer_len - i;
                    memmove(parser->buffer, &parser->buffer[i], remaining);
                    parser->buffer_len = remaining;
                }
                return 0;
            }
            
            // 读取数据长度（小端序）
            uint16_t data_len = parser->buffer[i + 2] | (parser->buffer[i + 3] << 8);
            uint32_t frame_len = 2 + 2 + data_len + 1 + 1;  // head + len + data + checksum + tail
            
            // 检查是否有完整帧
            if (i + frame_len <= parser->buffer_len) {
                // 检查帧尾
                if (parser->buffer[i + frame_len - 1] != 0xDD) {
                    // 帧尾不匹配，这是个假的帧头，跳过
                    continue;
                }
                
                // 复制完整帧
                memcpy(frame_out, &parser->buffer[i], frame_len);
                
                // 移除已处理的数据
                uint32_t remaining = parser->buffer_len - (i + frame_len);
                if (remaining > 0) {
                    memmove(parser->buffer, &parser->buffer[i + frame_len], remaining);
                }
                parser->buffer_len = remaining;
                parser->frames_parsed++;
                
                return frame_len;
            } else {
                // 找到帧头但数据不足，移除帧头之前的数据
                if (i > 0) {
                    uint32_t remaining = parser->buffer_len - i;
                    memmove(parser->buffer, &parser->buffer[i], remaining);
                    parser->buffer_len = remaining;
                }
                return 0;  // 等待更多数据
            }
        }
    }
    
    // 没找到帧头，保留最后1个字节（可能是0x00的开头）
    if (parser->buffer_len > 1) {
        parser->buffer[0] = parser->buffer[parser->buffer_len - 1];
        parser->buffer_len = 1;
    }
    
    return 0;
}

void tof_stream_task(void *pvParameters) {
    (void)pvParameters;
    
    // 为每个传感器分配帧解析器
    static MaixSenseFrameParser parser1 = {};   // UART1
    static MaixSenseFrameParser parser2 = {};   // UART2
    
    // 为每个传感器分配独立的帧缓冲区（交替发送）
    static uint8_t frame_buffer1[12000];        // UART1帧缓冲
    static uint8_t frame_buffer2[12000];        // UART2帧缓冲
    static bool frame1_ready = false;           // 帧1是否就绪
    static bool frame2_ready = false;           // 帧2是否就绪
    static uint16_t frame1_len = 0;
    static uint16_t frame2_len = 0;
    
    uint8_t uart_buf[512];                      // UART读取缓冲区
    
    // 调试计数器
    static uint32_t uart1_total_bytes = 0;
    static uint32_t uart2_total_bytes = 0;
    static uint32_t cached_frames = 0;          // 已写入推理缓存的帧数
    static uint32_t last_debug_time = 0;
    
    // 交替缓存状态：true=下次处理传感器1, false=下次处理传感器2
    static bool send_sensor1_next = true;
    
    ESP_LOGI(TAG, "Starting ToF Stream Task with Alternating Frame Sending");

    while (1) {
        bool did_work = false;
        // ===== 阶段1：接收并解析数据 =====
        
        // 处理UART1（允许覆盖旧帧，保留最新帧）
        size_t buffered_len = 0;
        uart_get_buffered_data_len(UART1_PORT, &buffered_len);
        if (buffered_len > 0) {
            int len = uart_read_bytes(UART1_PORT, uart_buf,
                                      (buffered_len > sizeof(uart_buf)) ? sizeof(uart_buf) : buffered_len,
                                      pdMS_TO_TICKS(2));
            if (len > 0) {
                uart1_total_bytes += len;
                did_work = true;

                // 添加到解析器缓冲区；若溢出则丢弃旧数据保留最新块
                if (parser1.buffer_len + (uint32_t)len < sizeof(parser1.buffer)) {
                    memcpy(&parser1.buffer[parser1.buffer_len], uart_buf, len);
                    parser1.buffer_len += (uint32_t)len;
                } else {
                    ESP_LOGW(TAG, "UART1 buffer overflow, dropping old data");
                    if ((uint32_t)len >= sizeof(parser1.buffer)) {
                        memcpy(parser1.buffer, &uart_buf[len - sizeof(parser1.buffer)], sizeof(parser1.buffer));
                        parser1.buffer_len = sizeof(parser1.buffer);
                    } else {
                        memcpy(parser1.buffer, uart_buf, len);
                        parser1.buffer_len = (uint32_t)len;
                    }
                }

                // 尝试解析完整帧（覆盖旧帧）
                uint32_t parsed_len = parse_maixsense_frame(&parser1, frame_buffer1);
                if (parsed_len > 0) {
                    frame1_ready = true;
                    frame1_len = parsed_len;
                }
            }
        }
        
        // 处理UART2（允许覆盖旧帧，保留最新帧）
        buffered_len = 0;
        uart_get_buffered_data_len(UART2_PORT, &buffered_len);
        if (buffered_len > 0) {
            int len = uart_read_bytes(UART2_PORT, uart_buf,
                                      (buffered_len > sizeof(uart_buf)) ? sizeof(uart_buf) : buffered_len,
                                      pdMS_TO_TICKS(2));
            if (len > 0) {
                uart2_total_bytes += len;
                did_work = true;

                // 添加到解析器缓冲区；若溢出则丢弃旧数据保留最新块
                if (parser2.buffer_len + (uint32_t)len < sizeof(parser2.buffer)) {
                    memcpy(&parser2.buffer[parser2.buffer_len], uart_buf, len);
                    parser2.buffer_len += (uint32_t)len;
                } else {
                    ESP_LOGW(TAG, "UART2 buffer overflow, dropping old data");
                    if ((uint32_t)len >= sizeof(parser2.buffer)) {
                        memcpy(parser2.buffer, &uart_buf[len - sizeof(parser2.buffer)], sizeof(parser2.buffer));
                        parser2.buffer_len = sizeof(parser2.buffer);
                    } else {
                        memcpy(parser2.buffer, uart_buf, len);
                        parser2.buffer_len = (uint32_t)len;
                    }
                }

                // 尝试解析完整帧（覆盖旧帧）
                uint32_t parsed_len = parse_maixsense_frame(&parser2, frame_buffer2);
                if (parsed_len > 0) {
                    frame2_ready = true;
                    frame2_len = parsed_len;
                }
            }
        }
        
        // ===== 阶段2：交替写入推理缓存 =====
        
        // 如果轮到处理传感器1且帧已就绪
        if (send_sensor1_next && frame1_ready) {
            handle_tof_payload(1, frame_buffer1, frame1_len);
            frame1_ready = false;
            send_sensor1_next = false;  // 下次处理传感器2
            cached_frames++;
            did_work = true;
        }
        // 如果轮到处理传感器2且帧已就绪
        else if (!send_sensor1_next && frame2_ready) {
            handle_tof_payload(2, frame_buffer2, frame2_len);
            frame2_ready = false;
            send_sensor1_next = true;   // 下次处理传感器1
            cached_frames++;
            did_work = true;
        }
        // 如果当前轮次的传感器没有帧，但另一个有，则跳过（保持严格交替）
        else if (send_sensor1_next && !frame1_ready && frame2_ready) {
            // 等待传感器1的帧，暂不处理传感器2
            vTaskDelay(pdMS_TO_TICKS(1));  // 短暂等待
        }
        else if (!send_sensor1_next && !frame2_ready && frame1_ready) {
            // 等待传感器2的帧，暂不处理传感器1
            vTaskDelay(pdMS_TO_TICKS(1));  // 短暂等待
        }
        
        // 每30秒打印状态统计
        uint32_t now = xTaskGetTickCount();
        if (now - last_debug_time > pdMS_TO_TICKS(30000)) {
            ESP_LOGI(TAG, "ToF Status: Sensor1=%lu frames, Sensor2=%lu frames, Cached=%lu frames",
                     parser1.frames_parsed, parser2.frames_parsed, cached_frames);
            last_debug_time = now;
        }

        if (did_work) {
            vTaskDelay(pdMS_TO_TICKS(1));
        } else {
            vTaskDelay(pdMS_TO_TICKS(5));
        }
    }
}

// ==========================================================
// 任务 2: MLX90640 数据缓存
// 负责从 MLXManager 获取计算好的温度，写入本地推理帧缓存。
// ==========================================================
void mlx_cache_task(void *pvParameters) {
    MLXManager *mlx = (MLXManager *)pvParameters;
    
    // 分配大缓冲区用于存放浮点数据
    // 768 float * 4 bytes = 3072 bytes
    static float temp_buf1[768];
    static float temp_buf2[768];

    ESP_LOGI(TAG, "Starting MLX cache task");

    while (1) {
        // 1. 获取最新数据 (线程安全复制)
        mlx->get_temperature_data(temp_buf1, temp_buf2);
        posture_update_mlx_frames(temp_buf1, temp_buf2);

        // 控制刷新率，例如 4Hz (250ms)，跟 MLXManager 内部的 FPS 匹配即可
        vTaskDelay(pdMS_TO_TICKS(250));
    }
}

// ==========================================================
// 辅助函数: 初始化物理 UART (支持指定波特率)
// ==========================================================
void init_physical_uart(uart_port_t uart_num, int tx_pin, int rx_pin, int baud_rate) {
    uart_config_t uart_config = {
        .baud_rate = baud_rate,
        .data_bits = UART_DATA_8_BITS,
        .parity    = UART_PARITY_DISABLE,
        .stop_bits = UART_STOP_BITS_1,
        .flow_ctrl = UART_HW_FLOWCTRL_DISABLE,
        .rx_flow_ctrl_thresh = 0,
#if defined(ARDUINO) && ESP_IDF_VERSION_MAJOR < 5
        .source_clk = UART_SCLK_XTAL,
#else
        .source_clk = UART_SCLK_DEFAULT,
#endif
        .flags = {},
    };
    // Buffer 大小设大一点 (4096)，防止高速数据溢出
    if (!s_uart_driver_installed[uart_num]) {
        ESP_ERROR_CHECK(uart_driver_install(uart_num, 4096, 512, 0, NULL, 0));
        s_uart_driver_installed[uart_num] = true;
    }
    ESP_ERROR_CHECK(uart_param_config(uart_num, &uart_config));
    ESP_ERROR_CHECK(uart_set_pin(uart_num, tx_pin, rx_pin, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE));
}

// 辅助函数: 重新配置UART波特率
void reconfigure_uart_baudrate(uart_port_t uart_num, int new_baud_rate) {
    ESP_ERROR_CHECK(uart_set_baudrate(uart_num, new_baud_rate));
    ESP_LOGI(TAG, "UART%d baudrate changed to %d", uart_num, new_baud_rate);
}

// 辅助函数: 等待UART响应
// 返回true表示收到响应，false表示超时
bool uart_wait_response(uart_port_t uart_num, const char* expected, uint32_t timeout_ms) {
    uint8_t buf[256];
    int total_read = 0;
    uint32_t start = xTaskGetTickCount();
    
    while ((xTaskGetTickCount() - start) < pdMS_TO_TICKS(timeout_ms)) {
        int len = uart_read_bytes(uart_num, buf + total_read, sizeof(buf) - total_read - 1, pdMS_TO_TICKS(50));
        if (len > 0) {
            total_read += len;
            buf[total_read] = '\0';
            
            // 如果不需要匹配特定字符串，只要有数据就返回
            if (expected == NULL) {
                ESP_LOGI(TAG, "UART%d Response: %s", uart_num, buf);
                return true;
            }
            
            // 检查是否包含期望的字符串
            if (strstr((char*)buf, expected) != NULL) {
                ESP_LOGI(TAG, "UART%d Response: %s", uart_num, buf);
                return true;
            }
        }
    }
    
    if (total_read > 0) {
        buf[total_read] = '\0';
        ESP_LOGW(TAG, "UART%d Timeout, got: %s", uart_num, buf);
    } else {
        ESP_LOGW(TAG, "UART%d Timeout, no response", uart_num);
    }
    return false;
}

static void uart_clear_input(uart_port_t uart_num) {
    uart_flush_input(uart_num);
    vTaskDelay(pdMS_TO_TICKS(20));
}

static bool tof_send_command_with_retry(uart_port_t uart_num,
                                        const char *sensor_name,
                                        const char *cmd,
                                        const char *expected,
                                        uint32_t timeout_ms,
                                        uint32_t retries) {
    for (uint32_t attempt = 1; attempt <= retries; ++attempt) {
        uart_clear_input(uart_num);
        ESP_LOGI(TAG, "%s cmd attempt %lu/%lu: %s",
                 sensor_name,
                 (unsigned long)attempt,
                 (unsigned long)retries,
                 cmd);
        uart_write_bytes(uart_num, cmd, strlen(cmd));
        if (uart_wait_response(uart_num, expected, timeout_ms)) {
            return true;
        }
        vTaskDelay(pdMS_TO_TICKS(TOF_UART_RETRY_GAP_MS));
    }
    return false;
}

static bool probe_sensor_baudrate(uart_port_t uart_num,
                                  const char *sensor_name,
                                  int baud_rate,
                                  uint32_t attempts) {
    reconfigure_uart_baudrate(uart_num, baud_rate);
    vTaskDelay(pdMS_TO_TICKS(TOF_UART_SWITCH_SETTLE_MS));

    for (uint32_t attempt = 1; attempt <= attempts; ++attempt) {
        uart_clear_input(uart_num);
        ESP_LOGI(TAG, "%s probe %lu/%lu at %d baud",
                 sensor_name,
                 (unsigned long)attempt,
                 (unsigned long)attempts,
                 baud_rate);
        uart_write_bytes(uart_num, TOF_CMD_BAUD_QUERY, strlen(TOF_CMD_BAUD_QUERY));
        if (uart_wait_response(uart_num, "+BAUD", TOF_PROBE_TIMEOUT_MS)) {
            return true;
        }
        vTaskDelay(pdMS_TO_TICKS(TOF_UART_RETRY_GAP_MS));
    }
    return false;
}

static int detect_sensor_baudrate(uart_port_t uart_num, const char *sensor_name) {
    if (probe_sensor_baudrate(uart_num, sensor_name, 115200, TOF_PROBE_ATTEMPTS_PER_BAUD)) {
        return 115200;
    }
    if (probe_sensor_baudrate(uart_num, sensor_name, TOF_TARGET_BAUDRATE, TOF_PROBE_ATTEMPTS_PER_BAUD)) {
        return TOF_TARGET_BAUDRATE;
    }
    return 0;
}

static bool switch_sensor_to_target_baud(uart_port_t uart_num,
                                         const char *sensor_name,
                                         int *current_baudrate) {
    if (current_baudrate == NULL || *current_baudrate == TOF_TARGET_BAUDRATE) {
        return true;
    }

    ESP_LOGI(TAG, "%s switching from %d to %d",
             sensor_name, *current_baudrate, TOF_TARGET_BAUDRATE);
    if (!tof_send_command_with_retry(uart_num, sensor_name, TOF_CMD_BAUD_921600, "OK", 1000, TOF_CMD_RETRIES)) {
        ESP_LOGW(TAG, "%s did not ACK baudrate switch, still trying to verify at %d",
                 sensor_name, TOF_TARGET_BAUDRATE);
    }

    reconfigure_uart_baudrate(uart_num, TOF_TARGET_BAUDRATE);
    vTaskDelay(pdMS_TO_TICKS(TOF_UART_SWITCH_SETTLE_MS));

    if (!probe_sensor_baudrate(uart_num, sensor_name, TOF_TARGET_BAUDRATE, TOF_PROBE_ATTEMPTS_PER_BAUD)) {
        ESP_LOGE(TAG, "%s failed to verify %d baud", sensor_name, TOF_TARGET_BAUDRATE);
        return false;
    }

    *current_baudrate = TOF_TARGET_BAUDRATE;
    return true;
}

static bool initialize_tof_sensors(void) {
    ESP_LOGI(TAG, "=== Phase 1: Auto-detect sensor baudrate ===");
    ESP_LOGI(TAG, "Waiting for ToF sensors to complete cold boot (%ums)...", TOF_COLD_BOOT_SETTLE_MS);
    vTaskDelay(pdMS_TO_TICKS(TOF_COLD_BOOT_SETTLE_MS));

    init_physical_uart(UART1_PORT, UART1_TX_PIN, UART1_RX_PIN, 115200);
    init_physical_uart(UART2_PORT, UART2_TX_PIN, UART2_RX_PIN, 115200);
    vTaskDelay(pdMS_TO_TICKS(TOF_UART_SWITCH_SETTLE_MS));

    int uart1_baud = detect_sensor_baudrate(UART1_PORT, "UART1");
    int uart2_baud = detect_sensor_baudrate(UART2_PORT, "UART2");

    if (uart1_baud == 0 || uart2_baud == 0) {
        ESP_LOGE(TAG, "Failed to detect ToF sensors: uart1=%d uart2=%d", uart1_baud, uart2_baud);
        return false;
    }

    ESP_LOGI(TAG, "Detected ToF baudrates: uart1=%d uart2=%d", uart1_baud, uart2_baud);

    ESP_LOGI(TAG, "Stopping sensor data output...");
    tof_send_command_with_retry(UART1_PORT, "UART1", TOF_CMD_DISP_OFF, "OK", 1000, TOF_CMD_RETRIES);
    tof_send_command_with_retry(UART2_PORT, "UART2", TOF_CMD_DISP_OFF, "OK", 1000, TOF_CMD_RETRIES);
    vTaskDelay(pdMS_TO_TICKS(120));

    ESP_LOGI(TAG, "=== Phase 2: Switch baudrate to %d ===", TOF_TARGET_BAUDRATE);
    bool uart1_switched = switch_sensor_to_target_baud(UART1_PORT, "UART1", &uart1_baud);
    bool uart2_switched = switch_sensor_to_target_baud(UART2_PORT, "UART2", &uart2_baud);
    if (!uart1_switched || !uart2_switched) {
        return false;
    }

    ESP_LOGI(TAG, "=== Phase 3: Verify %d communication ===", TOF_TARGET_BAUDRATE);
    bool uart1_ok = probe_sensor_baudrate(UART1_PORT, "UART1", TOF_TARGET_BAUDRATE, TOF_PROBE_ATTEMPTS_PER_BAUD);
    bool uart2_ok = probe_sensor_baudrate(UART2_PORT, "UART2", TOF_TARGET_BAUDRATE, TOF_PROBE_ATTEMPTS_PER_BAUD);
    if (!uart1_ok || !uart2_ok) {
        ESP_LOGE(TAG, "Final baudrate verification failed! uart1=%d uart2=%d", uart1_ok, uart2_ok);
        return false;
    }

    vTaskDelay(pdMS_TO_TICKS(100));

    ESP_LOGI(TAG, "=== Phase 4: Configure sensors ===");
    if (!tof_send_command_with_retry(UART1_PORT, "UART1", TOF_CMD_ANTIMMI, "OK", 1000, TOF_CMD_RETRIES) ||
        !tof_send_command_with_retry(UART2_PORT, "UART2", TOF_CMD_ANTIMMI, "OK", 1000, TOF_CMD_RETRIES)) {
        return false;
    }
    vTaskDelay(pdMS_TO_TICKS(100));

    if (!tof_send_command_with_retry(UART1_PORT, "UART1", TOF_CMD_FPS, "OK", 1000, TOF_CMD_RETRIES) ||
        !tof_send_command_with_retry(UART2_PORT, "UART2", TOF_CMD_FPS, "OK", 1000, TOF_CMD_RETRIES)) {
        return false;
    }
    vTaskDelay(pdMS_TO_TICKS(100));

    ESP_LOGI(TAG, "Sending AT+DISP=4 to start UART output...");
    if (!tof_send_command_with_retry(UART1_PORT, "UART1", TOF_CMD_DISP_ON, "OK", 1000, TOF_CMD_RETRIES) ||
        !tof_send_command_with_retry(UART2_PORT, "UART2", TOF_CMD_DISP_ON, "OK", 1000, TOF_CMD_RETRIES)) {
        return false;
    }

    uart_clear_input(UART1_PORT);
    uart_clear_input(UART2_PORT);
    vTaskDelay(pdMS_TO_TICKS(200));

    ESP_LOGI(TAG, "MaixSense ToF sensors initialized successfully!");
    return true;
}

#ifdef ARDUINO
void testpro3_setup(void) {
    Serial.begin(115200);
    delay(200);
#else
extern "C" void app_main(void) {
#endif
    // 1. 系统初始化
    ESP_LOGI(TAG, "ESP32-S3 Multi-Sensor Edge Starting...");
    ESP_LOGI(TAG, "Reset reason=%d", (int)esp_reset_reason());
    s_posture_data_mutex = xSemaphoreCreateMutex();
    ESP_ERROR_CHECK(s_posture_data_mutex ? ESP_OK : ESP_ERR_NO_MEM);

    // Start network services before sensor probing: an offline ToF sensor can
    // otherwise delay Wi-Fi connection for tens of seconds.
    init_wifi_and_mqtt();

    // ================================================================
    // 2. MaixSense ToF 传感器初始化 (自动波特率检测 + 配置)
    // 传感器可能是115200或921600，需要先检测再配置
    // ================================================================
    bool tof_ready = initialize_tof_sensors();
    if (!tof_ready) {
        ESP_LOGW(TAG, "ToF sensors were not ready on first attempt, waiting 1500ms before retry...");
        vTaskDelay(pdMS_TO_TICKS(1500));
        tof_ready = initialize_tof_sensors();
    }
    if (!tof_ready) {
        ESP_LOGE(TAG, "ToF initialization failed after retry; stream task will start but sensors may stay offline");
    }

    // ================================================================
    // 3. 初始化 Wi-Fi + MQTT (巴法云) 上传链路
    // ================================================================
    init_wifi_and_mqtt();

    // ================================================================
    // 4. 初始化 MLX 管理器 (C++ 对象)
    // ================================================================
    #if 1  // 启用 MLX 初始化
    // 使用 lambda 表达式将日志转发给 ESP_LOGI
    auto log_cb = [](const std::string& msg) {
        ESP_LOGI("MLX_LIB", "%s", msg.c_str());
    };

    MLXManager *mlx_manager = new MLXManager(log_cb);
    
    // 初始化 I2C 和传感器
    if (mlx_manager->initialize()) {
        mlx_manager->start(); // 启动计算线程
        ESP_LOGI(TAG, "MLXManager started successfully");
        
        xTaskCreate(mlx_cache_task, "mlx_cache", 4096, mlx_manager, 5, NULL);
    } else {
        ESP_LOGE(TAG, "MLXManager initialization failed!");
    }
    #else
    ESP_LOGW(TAG, "MLX90640 initialization disabled for USB testing");
    #endif

    // 5. 创建 ToF 数据接收任务
    BaseType_t task_ok = xTaskCreatePinnedToCore(tof_stream_task, "tof_stream", 8192, NULL, 4, NULL, 0);
    ESP_ERROR_CHECK(task_ok == pdPASS ? ESP_OK : ESP_ERR_NO_MEM);

    BaseType_t posture_task_ok = xTaskCreate(posture_inference_task, "posture_xnor", 8192, NULL, 3, NULL);
    ESP_ERROR_CHECK(posture_task_ok == pdPASS ? ESP_OK : ESP_ERR_NO_MEM);

    ESP_LOGI(TAG, "System Ready. Uploading posture results to Bemfa via WiFi/MQTT.");
}
