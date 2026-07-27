#include <Arduino.h>
#include <WiFi.h>
#include "config.h"
#include <WiFiClient.h>
#include <PubSubClient.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <Adafruit_NeoPixel.h>
#include <driver/i2s.h>
#include <esp_heap_caps.h>
#include <math.h>
#include <string.h>

#include "cry_model_data.h"

#include <TensorFlowLite_ESP32.h>
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#ifndef I2S_COMM_FORMAT_STAND_I2S
#define I2S_COMM_FORMAT_STAND_I2S I2S_COMM_FORMAT_I2S
#endif

/*
  ESP32-S3 + R60ABD1 breathing/sleep radar

  Wiring:
    Radar TXD -> ESP32-S3 GPIO18 (RADAR_RX_PIN)
    Radar RXD -> ESP32-S3 GPIO17 (RADAR_TX_PIN)
    Radar GND -> ESP32-S3 GND
    Radar VCC -> stable 5V supply, at least 200mA

    OLED VCC  -> ESP32-S3 3V3
    OLED GND  -> ESP32-S3 GND
    OLED SCL  -> ESP32-S3 GPIO9  (OLED_SCL_PIN, separate I2C bus)
    OLED SDA  -> ESP32-S3 GPIO8  (OLED_SDA_PIN, separate I2C bus)

    INMP441 VDD -> ESP32-S3 3V3
    INMP441 GND -> ESP32-S3 GND
    INMP441 SCK -> ESP32-S3 GPIO4 (MIC_BCLK_PIN)
    INMP441 WS  -> ESP32-S3 GPIO5 (MIC_WS_PIN)
    INMP441 SD  -> ESP32-S3 GPIO6 (MIC_SD_PIN)
    INMP441 L/R -> ESP32-S3 GND

    WS2812 V -> ESP32-S3 5V
    WS2812 G -> ESP32-S3 GND
    WS2812 S -> ESP32-S3 GPIO48 (WS2812_PIN)

    SHT30 VCC -> ESP32-S3 3V3
    SHT30 GND -> ESP32-S3 GND
    SHT30 SCL -> ESP32-S3 GPIO2  (environment I2C SCL)
    SHT30 SDA -> ESP32-S3 GPIO1  (environment I2C SDA)

    MQ-135 VCC -> ESP32-S3 3V3 or 5V
    MQ-135 GND -> ESP32-S3 GND
    MQ-135 DO  -> ESP32-S3 GPIO16 (MQ135_DO_PIN)
    MQ-135 AO  -> not connected

    Active buzzer VCC -> ESP32-S3 3V3
    Active buzzer GND -> ESP32-S3 GND
    Active buzzer I/O -> ESP32-S3 GPIO15 (BUZZER_PIN)

  Protocol:
    Header: 53 59
    Control: 81 breath, 85 heart, 80 presence
    Length: big-endian 2 bytes
    Checksum: low 8 bits of sum(header + control + command + length + data)
    Tail: 54 43
*/

static const int RADAR_RX_PIN = 18;       // ESP32-S3 RX, connect to radar TXD
static const int RADAR_TX_PIN = 17;       // ESP32-S3 TX, connect to radar RXD
static const uint32_t RADAR_BAUD = 115200;

static const int OLED_SDA_PIN = 8;
static const int OLED_SCL_PIN = 9;
static const uint8_t OLED_ADDR = 0x3C;
static const int OLED_WIDTH = 128;
static const int OLED_HEIGHT = 64;
static const int OLED_RESET_PIN = -1;

static const int ENV_SDA_PIN = 1;
static const int ENV_SCL_PIN = 2;

static const int WS2812_PIN = 48;
static const uint16_t WS2812_COUNT = 1;
static const uint8_t WS2812_BRIGHTNESS = 28;

static const uint8_t SHT30_ADDR_PRIMARY = 0x44;
static const uint8_t SHT30_ADDR_SECONDARY = 0x45;
static const int MQ135_DO_PIN = 16;
static const bool MQ135_DO_ACTIVE_LOW = true;  // Set false if DO is HIGH when air quality exceeds the threshold.
static const char *FIRMWARE_VERSION = "2026-07-24-baby-cry-model-diag-v2";
static const int BUZZER_PIN = 15;
static const bool ENABLE_BUZZER = true;
static const bool BUZZER_ACTIVE_LOW = true;  // Low-level trigger module: LOW = beep, HIGH = silent.
static const bool ENABLE_BUZZER_CRY_ALARM = true;
static const bool ENABLE_BUZZER_AIR_ALARM = true;
static const bool ENABLE_BUZZER_NOISE_MOTION_ALARM = false;  // Keep quiet by default; WS2812/web still warn.
static const uint32_t BUZZER_BOOT_MUTE_MS = 10000;
static const uint32_t BUZZER_DEBUG_INTERVAL_MS = 3000;
static const uint32_t ENV_READ_INTERVAL_MS = 3000;
static const uint32_t ENV_PUBLISH_INTERVAL_MS = 5000;
static const uint32_t ENV_RETRY_INTERVAL_MS = 10000;
static const float TEMP_LOW_C = 18.0f;
static const float TEMP_HIGH_C = 30.0f;
static const float TEMP_VALID_MIN_C = 5.0f;
static const float TEMP_VALID_MAX_C = 45.0f;
static const float HUM_LOW_PERCENT = 35.0f;
static const float HUM_HIGH_PERCENT = 70.0f;

static const i2s_port_t MIC_I2S_PORT = I2S_NUM_0;
static const int MIC_BCLK_PIN = 4;
static const int MIC_WS_PIN = 5;
static const int MIC_SD_PIN = 6;
static const uint32_t MIC_SAMPLE_RATE = 16000;
static const size_t MIC_READ_SAMPLES = kAudioSampleRateHz * kInferenceHopMs / 1000;
static const uint32_t AUDIO_PROCESS_INTERVAL_MS = kInferenceHopMs;
static const uint32_t AUDIO_PUBLISH_INTERVAL_MS = 3000;
static const int NOISE_QUIET_DB = 38;
static const int NOISE_NOISY_DB = 58;
static const int CRY_ARENA_BYTES = 240 * 1024;
static const int CRY_TFLITE_SCHEMA_VERSION = 3;

static const bool ENABLE_WAVE_REPORT = true;
static const uint32_t QUERY_INTERVAL_MS = 3000;
static const uint32_t STATUS_PUBLISH_INTERVAL_MS = 3000;
static const uint32_t NETWORK_PRINT_INTERVAL_MS = 5000;
static const uint32_t OLED_REFRESH_INTERVAL_MS = 1000;
static const uint32_t OLED_RETRY_INTERVAL_MS = 5000;

// Set to your board LED GPIO if you want blink status. Use -1 to disable.
// Common ESP32-S3 boards may use GPIO48 for RGB LED, but not all boards are the same.
static const int STATUS_LED_PIN = -1;

// Change these before uploading.
const char *WIFI_SSID = CONFIG_WIFI_SSID;
const char *WIFI_PASSWORD = CONFIG_WIFI_PASSWORD;

const char *MQTT_SERVER = CONFIG_MQTT_SERVER;
const uint16_t MQTT_PORT = CONFIG_MQTT_PORT;
const char *MQTT_CLIENT_ID = CONFIG_MQTT_CLIENT_ID;

const char *TOPIC_RADAR_STATUS = "radarstatus";
const char *TOPIC_BREATH_WAVE = "breathwave";
const char *TOPIC_HEART_WAVE = "heartwave";
const char *TOPIC_NOISE_LEVEL = "noiselevel";
const char *TOPIC_CRY_STATUS = "crystatus";
const char *TOPIC_ENV_STATUS = "envstatus";

WiFiClient wifiClient;
PubSubClient mqttClient(wifiClient);
TwoWire envWire = TwoWire(0);
TwoWire oledWire = TwoWire(1);
Adafruit_SSD1306 display(OLED_WIDTH, OLED_HEIGHT, &oledWire, OLED_RESET_PIN);
Adafruit_NeoPixel statusPixel(WS2812_COUNT, WS2812_PIN, NEO_GRB + NEO_KHZ800);

struct VitalSigns {
  uint8_t breathRate = 0;
  uint8_t heartRate = 0;
  uint8_t breathStatus = 0;
  uint8_t presence = 0;
  uint8_t motion = 0;
  uint8_t bodyMove = 0;
  uint16_t distanceCm = 0;
  bool breathWaveActive = false;
  bool heartWaveActive = false;
  uint8_t breathWaveMin = 0;
  uint8_t breathWaveMax = 0;
  uint8_t heartWaveMin = 0;
  uint8_t heartWaveMax = 0;
  uint32_t lastBreathMs = 0;
  uint32_t lastHeartMs = 0;
  uint32_t lastPresenceMs = 0;
  uint32_t lastDistanceMs = 0;
};

VitalSigns vital;

struct AudioStatus {
  bool micReady = false;
  bool cryModelReady = false;
  int cryModelDiag = 0;
  int noiseDb = 0;
  int noiseLevel = 0;
  int cryDetected = 0;
  int cryConfidence = 0;
  float cryProbability = 0;
  float speechProbability = 0;
  bool speechVeto = false;
  float rms = 0;
  float zcr = 0;
  float roughness = 0;
  uint32_t lastAudioProcessMs = 0;
  uint32_t lastAudioPublishMs = 0;
};

AudioStatus audio;

static const int CRY_FFT_SIZE = kFftLength;
static const int CRY_SPECTROGRAM_BINS = CRY_FFT_SIZE / 2 + 1;
static const int CRY_AUDIO_HOP_SAMPLES = kAudioSampleRateHz * kInferenceHopMs / 1000;
static const float CRY_PI = 3.14159265358979323846f;

static float cryAudioWindow[kAudioWindowSamples];
static float cryHann[kStftFrameLength];
static float cryMel[CRY_SPECTROGRAM_BINS][kFeatureBins];
static float cryFftReal[CRY_FFT_SIZE];
static float cryFftImag[CRY_FFT_SIZE];
static float cryFeatures[kFeatureFrames * kFeatureBins];
static int32_t cryI2sRaw[CRY_AUDIO_HOP_SAMPLES];
static bool cryRecent[kTemporalWindowCount] = {false, false, false, false};
static int cryRecentCount = 0;

static uint8_t *cryArena = nullptr;
static uint8_t *speechArena = nullptr;
static tflite::MicroErrorReporter cryErrorReporter;
static tflite::ErrorReporter *cryReporter = &cryErrorReporter;
static const tflite::Model *babyCryModel = nullptr;
static const tflite::Model *speechVetoModel = nullptr;
static tflite::MicroInterpreter *babyCryInterpreter = nullptr;
static tflite::MicroInterpreter *speechVetoInterpreter = nullptr;
static TfLiteTensor *babyCryInput = nullptr;
static TfLiteTensor *speechVetoInput = nullptr;
static TfLiteTensor *babyCryOutput = nullptr;
static TfLiteTensor *speechVetoOutput = nullptr;
static tflite::MicroMutableOpResolver<8> cryOpResolver;

struct EnvStatus {
  bool sht30Ready = false;
  uint8_t sht30Addr = SHT30_ADDR_PRIMARY;
  float temperatureC = NAN;
  float humidityPercent = NAN;
  uint8_t mq135Do = 0;
  uint8_t airLevel = 0;
  uint32_t lastReadMs = 0;
  uint32_t lastPublishMs = 0;
  uint32_t lastRetryMs = 0;
};

EnvStatus env;

static uint8_t rxFrame[128];
static size_t rxLen = 0;
static uint32_t lastQueryMs = 0;
static uint32_t lastStatusPublishMs = 0;
static uint32_t lastMqttReconnectAttemptMs = 0;
static uint32_t lastNetworkPrintMs = 0;
static uint32_t lastOledRefreshMs = 0;
static uint32_t lastOledRetryMs = 0;
static uint32_t lastBuzzerDebugMs = 0;
static bool lastBuzzerCommand = false;
static bool buzzerArmed = false;
static const char *lastBuzzerReason = "init";
static bool statusDirty = false;
static bool oledReady = false;
static uint8_t oledActiveAddr = OLED_ADDR;

bool i2cDeviceFound(TwoWire &bus, uint8_t addr);
bool environmentLooksBad();

void forceBuzzerSilentPin() {
  if (!ENABLE_BUZZER) return;
  const int inactiveLevel = BUZZER_ACTIVE_LOW ? HIGH : LOW;
  digitalWrite(BUZZER_PIN, inactiveLevel);
  pinMode(BUZZER_PIN, OUTPUT);
  digitalWrite(BUZZER_PIN, inactiveLevel);
}

uint8_t motionLevel(uint8_t bodyMove) {
  if (vital.presence == 0) return 0;
  if (bodyMove <= 1) return 1;
  if (bodyMove <= 30) return 2;
  if (bodyMove <= 60) return 3;
  return 4;
}

String formatWavePayload(const uint8_t *data, uint16_t len) {
  String payload = "#";
  for (uint16_t i = 0; i < len; ++i) {
    payload += String((int)data[i]);
    payload += "#";
  }
  return payload;
}

void publishMqtt(const char *topic, const String &payload, bool retained = false) {
  if (!mqttClient.connected()) return;
  const bool ok = mqttClient.publish(topic, payload.c_str(), retained);
  Serial.print("[MQTT] ");
  Serial.print(topic);
  Serial.print(" <= ");
  Serial.print(payload);
  Serial.print(" ");
  Serial.println(ok ? "OK" : "FAIL");
}

bool vitalDataValid() {
  return (vital.presence || vital.distanceCm > 0) &&
         vital.breathWaveActive &&
         vital.heartWaveActive &&
         vital.breathRate > 0 &&
         vital.breathRate <= 40 &&
         vital.heartRate >= 40 &&
         vital.heartRate <= 180;
}

void markStatusDirty() {
  statusDirty = true;
}

bool heartRateLooksValid(uint8_t heartRate) {
  return heartRate >= 40 && heartRate <= 180;
}

bool breathRateLooksValid(uint8_t breathRate) {
  return breathRate > 0 && breathRate <= 40;
}

void setStatusPixel(uint8_t red, uint8_t green, uint8_t blue) {
  statusPixel.setPixelColor(0, statusPixel.Color(red, green, blue));
  statusPixel.show();
}

void setupStatusPixel() {
  statusPixel.begin();
  statusPixel.setBrightness(WS2812_BRIGHTNESS);
  setStatusPixel(0, 0, 24);
  Serial.print("[WS2812] ready on GPIO");
  Serial.println(WS2812_PIN);
}

void updateStatusPixel() {
  const uint32_t now = millis();
  const bool blinkFast = (now / 180) % 2 == 0;
  const bool blinkSlow = (now / 520) % 2 == 0;
  const float breath = (sinf(now / 850.0f) + 1.0f) * 0.5f;
  const uint8_t glow = (uint8_t)(8 + breath * 30);

  if (audio.cryDetected) {
    setStatusPixel(blinkFast ? 90 : 8, 0, 0);          // baby cry: red fast blink
    return;
  }

  if (audio.noiseLevel >= 2) {
    setStatusPixel(blinkSlow ? 95 : 8, blinkSlow ? 38 : 2, 0);  // noisy: orange blink
    return;
  }

  if (env.airLevel >= 2 || environmentLooksBad()) {
    setStatusPixel(blinkSlow ? 70 : 8, blinkSlow ? 20 : 0, blinkSlow ? 70 : 8);  // environment warning: magenta blink
    return;
  }

  if (vital.presence && vital.bodyMove > 30) {
    setStatusPixel(blinkSlow ? 90 : 8, blinkSlow ? 72 : 5, 0);  // high movement: yellow blink
    return;
  }

  if (WiFi.status() != WL_CONNECTED) {
    setStatusPixel(blinkSlow ? 40 : 0, 0, blinkSlow ? 75 : 8);  // WiFi issue: purple blink
    return;
  }

  if (!mqttClient.connected()) {
    setStatusPixel(0, 0, blinkSlow ? 90 : 8);          // MQTT issue: blue blink
    return;
  }

  if (!vital.presence) {
    setStatusPixel(0, 0, 18);                          // no person: dim blue
    return;
  }

  if (!vitalDataValid()) {
    setStatusPixel(55, 42, 0);                         // radar unstable: amber
    return;
  }

  setStatusPixel(0, glow, glow / 2);                   // normal: soft green breathing
}

const char *noiseLabel(int level) {
  switch (level) {
    case 0: return "quiet";
    case 1: return "normal";
    case 2: return "noisy";
    default: return "unknown";
  }
}

int classifyNoiseLevel(int db) {
  if (db < NOISE_QUIET_DB) return 0;
  if (db < NOISE_NOISY_DB) return 1;
  return 2;
}

uint8_t readMq135DigitalAlert() {
  const int level = digitalRead(MQ135_DO_PIN);
  const bool alert = MQ135_DO_ACTIVE_LOW ? (level == LOW) : (level == HIGH);
  return alert ? 1 : 0;
}

uint8_t classifyAirLevel(uint8_t mq135Alert) {
  return mq135Alert ? 2 : 0;
}

bool environmentLooksBad() {
  if (env.airLevel >= 2) return true;
  if (!isnan(env.temperatureC) && (env.temperatureC < TEMP_LOW_C || env.temperatureC > TEMP_HIGH_C)) return true;
  if (!isnan(env.humidityPercent) && (env.humidityPercent < HUM_LOW_PERCENT || env.humidityPercent > HUM_HIGH_PERCENT)) return true;
  return false;
}

void setBuzzer(bool on) {
  if (!ENABLE_BUZZER) return;
  const int activeLevel = BUZZER_ACTIVE_LOW ? LOW : HIGH;
  const int inactiveLevel = BUZZER_ACTIVE_LOW ? HIGH : LOW;
  digitalWrite(BUZZER_PIN, on ? activeLevel : inactiveLevel);
}

void setupBuzzer() {
  if (!ENABLE_BUZZER) return;
  forceBuzzerSilentPin();
  pinMode(BUZZER_PIN, INPUT_PULLUP);
  delay(20);
  digitalWrite(BUZZER_PIN, BUZZER_ACTIVE_LOW ? HIGH : LOW);
  pinMode(BUZZER_PIN, OUTPUT);
  setBuzzer(false);
  Serial.print("[BUZZER] ready on GPIO");
  Serial.println(BUZZER_PIN);
}

void commandBuzzer(bool on, const char *reason) {
  setBuzzer(on);

  const uint32_t now = millis();
  if (on != lastBuzzerCommand || reason != lastBuzzerReason || now - lastBuzzerDebugMs >= BUZZER_DEBUG_INTERVAL_MS) {
    lastBuzzerCommand = on;
    lastBuzzerReason = reason;
    lastBuzzerDebugMs = now;
    Serial.print("[BUZZER] reason=");
    Serial.print(reason);
    Serial.print(", cmd=");
    Serial.print(on ? "ON" : "OFF");
    Serial.print(", gpio");
    Serial.print(BUZZER_PIN);
    Serial.print("=");
    Serial.println(on ? (BUZZER_ACTIVE_LOW ? "LOW" : "HIGH") : (BUZZER_ACTIVE_LOW ? "HIGH" : "LOW"));
  }
}

bool buzzerPulse(uint32_t periodMs, uint32_t pulseMs) {
  return (millis() % periodMs) < pulseMs;
}

void updateBuzzer() {
  if (!ENABLE_BUZZER) return;
  const uint32_t now = millis();
  const bool cryAlarm = ENABLE_BUZZER_CRY_ALARM && audio.cryDetected;
  const bool airAlarm = ENABLE_BUZZER_AIR_ALARM && env.airLevel >= 2;
  const bool noiseMotionAlarm = ENABLE_BUZZER_NOISE_MOTION_ALARM &&
                                (audio.noiseLevel >= 2 || (vital.presence && vital.bodyMove > 30));

  if (now < BUZZER_BOOT_MUTE_MS) {
    commandBuzzer(false, "boot-mute");
    return;
  }

  if (!buzzerArmed) {
    if (!cryAlarm && !airAlarm && !noiseMotionAlarm) {
      buzzerArmed = true;
      commandBuzzer(false, "armed");
    } else {
      commandBuzzer(false, "wait-clear");
    }
    return;
  }

  if (cryAlarm) {
    commandBuzzer(buzzerPulse(8000, 80), "cry");
    return;
  }

  if (airAlarm) {
    commandBuzzer(buzzerPulse(12000, 70), "air");
    return;
  }

  if (noiseMotionAlarm) {
    commandBuzzer(buzzerPulse(15000, 60), "noise-motion");
    return;
  }

  commandBuzzer(false, "normal");
}

uint8_t sht30Crc8(const uint8_t *data, uint8_t len) {
  uint8_t crc = 0xFF;
  for (uint8_t i = 0; i < len; ++i) {
    crc ^= data[i];
    for (uint8_t bit = 0; bit < 8; ++bit) {
      crc = (crc & 0x80) ? (crc << 1) ^ 0x31 : (crc << 1);
    }
  }
  return crc;
}

bool readSht30(float &temperatureC, float &humidityPercent) {
  if (!env.sht30Ready) return false;
  envWire.beginTransmission(env.sht30Addr);
  envWire.write(0x2C);
  envWire.write(0x06);
  if (envWire.endTransmission() != 0) return false;
  delay(18);
  envWire.requestFrom((int)env.sht30Addr, 6);
  if (envWire.available() < 6) return false;

  uint8_t data[6];
  for (uint8_t i = 0; i < 6; ++i) {
    data[i] = envWire.read();
  }

  if (sht30Crc8(data, 2) != data[2] || sht30Crc8(data + 3, 2) != data[5]) {
    return false;
  }

  const uint16_t rawTemp = ((uint16_t)data[0] << 8) | data[1];
  const uint16_t rawHum = ((uint16_t)data[3] << 8) | data[4];
  temperatureC = -45.0f + 175.0f * ((float)rawTemp / 65535.0f);
  humidityPercent = 100.0f * ((float)rawHum / 65535.0f);

  Serial.print("[SHT30] rawTemp=");
  Serial.print(rawTemp);
  Serial.print(", rawHum=");
  Serial.print(rawHum);
  Serial.print(", temp=");
  Serial.print(temperatureC, 2);
  Serial.print(", hum=");
  Serial.println(humidityPercent, 2);

  return true;
}

void setupEnvironmentSensors() {
  env.sht30Ready = false;

  Serial.println("[ENV] scanning environment sensors");
  scanI2cBus(envWire, "ENV bus", ENV_SDA_PIN, ENV_SCL_PIN);

  if (i2cDeviceFound(envWire, SHT30_ADDR_PRIMARY)) {
    env.sht30Addr = SHT30_ADDR_PRIMARY;
    env.sht30Ready = true;
  } else if (i2cDeviceFound(envWire, SHT30_ADDR_SECONDARY)) {
    env.sht30Addr = SHT30_ADDR_SECONDARY;
    env.sht30Ready = true;
  }

  pinMode(MQ135_DO_PIN, INPUT_PULLUP);

  Serial.print("[ENV] SHT30=");
  Serial.print(env.sht30Ready ? "OK 0x" : "MISS");
  if (env.sht30Ready) Serial.print(env.sht30Addr, HEX);
  Serial.print(", MQ135 DO GPIO");
  Serial.print(MQ135_DO_PIN);
  Serial.print(", active=");
  Serial.println(MQ135_DO_ACTIVE_LOW ? "LOW" : "HIGH");
}

void retryEnvironmentSensorsIfNeeded() {
  if (env.sht30Ready) return;

  const uint32_t now = millis();
  if (now - env.lastRetryMs < ENV_RETRY_INTERVAL_MS) return;
  env.lastRetryMs = now;

  Serial.println("[ENV] retry sensor detection");
  setupEnvironmentSensors();
}

void readEnvironmentSensors() {
  const uint32_t now = millis();
  if (now - env.lastReadMs < ENV_READ_INTERVAL_MS) return;
  env.lastReadMs = now;
  retryEnvironmentSensorsIfNeeded();

  float temperatureC = NAN;
  float humidityPercent = NAN;
  if (readSht30(temperatureC, humidityPercent)) {
    if (temperatureC >= TEMP_VALID_MIN_C && temperatureC <= TEMP_VALID_MAX_C) {
      env.temperatureC = temperatureC;
    } else {
      env.temperatureC = NAN;
      Serial.println("[ENV] SHT30 temperature invalid, check sensor wiring/module");
    }
    env.humidityPercent = humidityPercent;
  } else if (env.sht30Ready) {
    Serial.println("[ENV] SHT30 read failed");
    env.sht30Ready = false;
  }

  env.mq135Do = readMq135DigitalAlert();
  env.airLevel = classifyAirLevel(env.mq135Do);

  Serial.print("[ENV] temp=");
  if (isnan(env.temperatureC)) Serial.print("--");
  else Serial.print(env.temperatureC, 1);
  Serial.print(" C, hum=");
  if (isnan(env.humidityPercent)) Serial.print("--");
  else Serial.print(env.humidityPercent, 1);
  Serial.print(" %, mq135DO=");
  Serial.print(env.mq135Do);
  Serial.print(", airLevel=");
  Serial.println(env.airLevel);
}

void publishEnvironmentStatus() {
  const uint32_t now = millis();
  if (now - env.lastPublishMs < ENV_PUBLISH_INTERVAL_MS) return;
  env.lastPublishMs = now;

  // #tempC_x10#humidity_x10#mq135Alert#airLevel#
  String payload = "#";
  payload += String(isnan(env.temperatureC) ? -999 : (int)round(env.temperatureC * 10.0f));
  payload += "#";
  payload += String(isnan(env.humidityPercent) ? -1 : (int)round(env.humidityPercent * 10.0f));
  payload += "#";
  payload += String((int)env.mq135Do);
  payload += "#";
  payload += String((int)env.airLevel);
  payload += "#";
  publishMqtt(TOPIC_ENV_STATUS, payload, true);
}

float cryHzToMel(float hz) {
  return 2595.0f * log10f(1.0f + hz / 700.0f);
}

float cryMelToHz(float mel) {
  return 700.0f * (powf(10.0f, mel / 2595.0f) - 1.0f);
}

void buildCryHannWindow() {
  for (int i = 0; i < kStftFrameLength; ++i) {
    cryHann[i] = 0.5f - 0.5f * cosf(2.0f * CRY_PI * i / (kStftFrameLength - 1));
  }
}

void buildCryMelMatrix() {
  memset(cryMel, 0, sizeof(cryMel));
  const float lowerMel = cryHzToMel(kMelLowerHz);
  const float upperMel = cryHzToMel(kMelUpperHz);
  int binPoints[kFeatureBins + 2];

  for (int i = 0; i < kFeatureBins + 2; ++i) {
    const float mel = lowerMel + (upperMel - lowerMel) * i / (kFeatureBins + 1);
    const float hz = cryMelToHz(mel);
    int bin = (int)floorf((CRY_FFT_SIZE + 1) * hz / kAudioSampleRateHz);
    bin = constrain(bin, 0, CRY_SPECTROGRAM_BINS - 1);
    binPoints[i] = bin;
  }

  for (int mel = 0; mel < kFeatureBins; ++mel) {
    const int left = binPoints[mel];
    const int center = binPoints[mel + 1];
    const int right = binPoints[mel + 2];
    for (int bin = left; bin < center; ++bin) {
      if (center != left) {
        cryMel[bin][mel] = (float)(bin - left) / (float)(center - left);
      }
    }
    for (int bin = center; bin < right; ++bin) {
      if (right != center) {
        cryMel[bin][mel] = (float)(right - bin) / (float)(right - center);
      }
    }
  }
}

void cryFft512(float *real, float *imag) {
  for (int i = 1, j = 0; i < CRY_FFT_SIZE; ++i) {
    int bit = CRY_FFT_SIZE >> 1;
    for (; j & bit; bit >>= 1) {
      j ^= bit;
    }
    j ^= bit;
    if (i < j) {
      const float tr = real[i];
      real[i] = real[j];
      real[j] = tr;
      const float ti = imag[i];
      imag[i] = imag[j];
      imag[j] = ti;
    }
  }

  for (int len = 2; len <= CRY_FFT_SIZE; len <<= 1) {
    const float angle = -2.0f * CRY_PI / len;
    const float wlenR = cosf(angle);
    const float wlenI = sinf(angle);
    for (int i = 0; i < CRY_FFT_SIZE; i += len) {
      float wr = 1.0f;
      float wi = 0.0f;
      for (int j = 0; j < len / 2; ++j) {
        const int u = i + j;
        const int v = i + j + len / 2;
        const float vr = real[v] * wr - imag[v] * wi;
        const float vi = real[v] * wi + imag[v] * wr;
        real[v] = real[u] - vr;
        imag[v] = imag[u] - vi;
        real[u] += vr;
        imag[u] += vi;
        const float nextWr = wr * wlenR - wi * wlenI;
        wi = wr * wlenI + wi * wlenR;
        wr = nextWr;
      }
    }
  }
}

void computeCryFeatures() {
  float sum = 0.0f;
  float sumSq = 0.0f;
  int featureIndex = 0;

  for (int frame = 0; frame < kFeatureFrames; ++frame) {
    const int offset = frame * kStftFrameStep;
    memset(cryFftReal, 0, sizeof(cryFftReal));
    memset(cryFftImag, 0, sizeof(cryFftImag));
    for (int i = 0; i < kStftFrameLength; ++i) {
      cryFftReal[i] = cryAudioWindow[offset + i] * cryHann[i];
    }
    cryFft512(cryFftReal, cryFftImag);

    float power[CRY_SPECTROGRAM_BINS];
    for (int bin = 0; bin < CRY_SPECTROGRAM_BINS; ++bin) {
      power[bin] = cryFftReal[bin] * cryFftReal[bin] + cryFftImag[bin] * cryFftImag[bin];
    }

    for (int mel = 0; mel < kFeatureBins; ++mel) {
      float value = 0.0f;
      for (int bin = 0; bin < CRY_SPECTROGRAM_BINS; ++bin) {
        value += power[bin] * cryMel[bin][mel];
      }
      value = logf(value + 1.0e-6f);
      cryFeatures[featureIndex++] = value;
      sum += value;
      sumSq += value * value;
    }
  }

  const int count = kFeatureFrames * kFeatureBins;
  const float mean = sum / count;
  float variance = sumSq / count - mean * mean;
  if (variance < 1.0e-10f) variance = 1.0e-10f;
  const float invStd = 1.0f / sqrtf(variance);
  for (int i = 0; i < count; ++i) {
    cryFeatures[i] = (cryFeatures[i] - mean) * invStd;
  }
}

void quantizeCryInput(TfLiteTensor *input) {
  const float scale = input->params.scale;
  const int zero = input->params.zero_point;
  int8_t *dst = input->data.int8;
  const int count = kFeatureFrames * kFeatureBins;
  for (int i = 0; i < count; ++i) {
    int value = (int)lrintf(cryFeatures[i] / scale + zero);
    value = constrain(value, -128, 127);
    dst[i] = (int8_t)value;
  }
}

float dequantCryOutput(TfLiteTensor *output) {
  return ((int)output->data.int8[0] - output->params.zero_point) * output->params.scale;
}

float runCryModel(tflite::MicroInterpreter *interpreter, TfLiteTensor *input, TfLiteTensor *output) {
  if (!interpreter || !input || !output) return 0.0f;
  quantizeCryInput(input);
  if (interpreter->Invoke() != kTfLiteOk) {
    return 0.0f;
  }
  return constrain(dequantCryOutput(output), 0.0f, 1.0f);
}

void pushCryDecision(bool positive) {
  if (cryRecentCount < kTemporalWindowCount) {
    cryRecent[cryRecentCount++] = positive;
    return;
  }
  for (int i = 1; i < kTemporalWindowCount; ++i) {
    cryRecent[i - 1] = cryRecent[i];
  }
  cryRecent[kTemporalWindowCount - 1] = positive;
}

int recentCryPositiveCount() {
  int count = 0;
  for (int i = 0; i < cryRecentCount; ++i) {
    if (cryRecent[i]) ++count;
  }
  return count;
}

bool setupCryModels() {
  audio.cryModelDiag = 0;
  buildCryHannWindow();
  buildCryMelMatrix();
  memset(cryAudioWindow, 0, sizeof(cryAudioWindow));

  if (!psramFound()) {
    Serial.println("[CRY MODEL] PSRAM not found, model disabled");
    audio.cryModelDiag = -1;
    return false;
  }

  cryOpResolver.AddConv2D();
  cryOpResolver.AddDepthwiseConv2D();
  cryOpResolver.AddFullyConnected();
  cryOpResolver.AddLogistic();
  cryOpResolver.AddMaxPool2D();
  cryOpResolver.AddMean();
  cryOpResolver.AddReshape();
  cryOpResolver.AddQuantize();

  babyCryModel = tflite::GetModel(g_baby_cry_model);
  speechVetoModel = tflite::GetModel(g_speech_veto_model);
  if (babyCryModel->version() != CRY_TFLITE_SCHEMA_VERSION || speechVetoModel->version() != CRY_TFLITE_SCHEMA_VERSION) {
    Serial.println("[CRY MODEL] TFLite schema mismatch");
    audio.cryModelDiag = -2;
    return false;
  }

  cryArena = (uint8_t *)heap_caps_malloc(CRY_ARENA_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  speechArena = (uint8_t *)heap_caps_malloc(CRY_ARENA_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (!cryArena || !speechArena) {
    Serial.println("[CRY MODEL] tensor arena allocation failed");
    audio.cryModelDiag = -3;
    return false;
  }

  static tflite::MicroInterpreter cryInterpreter(babyCryModel, cryOpResolver, cryArena, CRY_ARENA_BYTES, cryReporter);
  static tflite::MicroInterpreter speechInterpreter(speechVetoModel, cryOpResolver, speechArena, CRY_ARENA_BYTES, cryReporter);
  babyCryInterpreter = &cryInterpreter;
  speechVetoInterpreter = &speechInterpreter;

  if (babyCryInterpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("[CRY MODEL] baby cry AllocateTensors failed");
    audio.cryModelDiag = -4;
    return false;
  }
  if (speechVetoInterpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("[CRY MODEL] speech veto AllocateTensors failed");
    audio.cryModelDiag = -5;
    return false;
  }

  babyCryInput = babyCryInterpreter->input(0);
  speechVetoInput = speechVetoInterpreter->input(0);
  babyCryOutput = babyCryInterpreter->output(0);
  speechVetoOutput = speechVetoInterpreter->output(0);
  audio.cryModelDiag = 1;
  Serial.println("[CRY MODEL] ready: baby cry + speech veto");
  return true;
}

void setupMicrophone() {
  i2s_config_t i2sConfig = {};
  i2sConfig.mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX);
  i2sConfig.sample_rate = MIC_SAMPLE_RATE;
  i2sConfig.bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT;
  i2sConfig.channel_format = I2S_CHANNEL_FMT_ONLY_LEFT;
  i2sConfig.communication_format = I2S_COMM_FORMAT_STAND_I2S;
  i2sConfig.intr_alloc_flags = ESP_INTR_FLAG_LEVEL1;
  i2sConfig.dma_buf_count = 8;
  i2sConfig.dma_buf_len = 512;
  i2sConfig.use_apll = false;
  i2sConfig.tx_desc_auto_clear = false;
  i2sConfig.fixed_mclk = 0;

  i2s_pin_config_t pinConfig = {};
  pinConfig.bck_io_num = MIC_BCLK_PIN;
  pinConfig.ws_io_num = MIC_WS_PIN;
  pinConfig.data_out_num = I2S_PIN_NO_CHANGE;
  pinConfig.data_in_num = MIC_SD_PIN;

  esp_err_t err = i2s_driver_install(MIC_I2S_PORT, &i2sConfig, 0, nullptr);
  if (err == ESP_OK) {
    err = i2s_set_pin(MIC_I2S_PORT, &pinConfig);
  }
  if (err == ESP_OK) {
    i2s_zero_dma_buffer(MIC_I2S_PORT);
    audio.micReady = true;
    Serial.print("[MIC] INMP441 ready, BCLK GPIO");
    Serial.print(MIC_BCLK_PIN);
    Serial.print(", WS GPIO");
    Serial.print(MIC_WS_PIN);
    Serial.print(", SD GPIO");
    Serial.println(MIC_SD_PIN);
    audio.cryModelReady = setupCryModels();
  } else {
    audio.micReady = false;
    Serial.print("[MIC] init failed, esp_err=");
    Serial.println((int)err);
  }
}

bool readMicrophoneHop() {
  const size_t wanted = sizeof(cryI2sRaw);
  uint8_t *writePtr = (uint8_t *)cryI2sRaw;
  size_t total = 0;
  const uint32_t startMs = millis();

  while (total < wanted && millis() - startMs < 800) {
    size_t bytesRead = 0;
    const esp_err_t err = i2s_read(MIC_I2S_PORT, writePtr + total, wanted - total, &bytesRead, 100 / portTICK_PERIOD_MS);
    if (err != ESP_OK) {
      return false;
    }
    total += bytesRead;
  }
  return total == wanted;
}

void updateNoiseFeaturesFromHop() {
  double sum = 0;
  for (size_t i = 0; i < MIC_READ_SAMPLES; ++i) {
    sum += (cryI2sRaw[i] >> 14);
  }
  const double mean = sum / MIC_READ_SAMPLES;

  double squareSum = 0;
  double diffSum = 0;
  size_t zeroCross = 0;
  int32_t previous = (int32_t)((cryI2sRaw[0] >> 14) - mean);

  for (size_t i = 0; i < MIC_READ_SAMPLES; ++i) {
    const int32_t centered = (int32_t)((cryI2sRaw[i] >> 14) - mean);
    squareSum += (double)centered * centered;
    if (i > 0) {
      diffSum += abs(centered - previous);
      if ((centered >= 0 && previous < 0) || (centered < 0 && previous >= 0)) {
        zeroCross += 1;
      }
    }
    previous = centered;
  }

  audio.rms = sqrt(squareSum / MIC_READ_SAMPLES);
  audio.zcr = (float)zeroCross / (float)MIC_READ_SAMPLES;
  audio.roughness = (float)(diffSum / max((size_t)1, MIC_READ_SAMPLES - 1));
  audio.noiseDb = (int)round(20.0f * log10f(max(audio.rms, 1.0f)) - 6.0f);
  audio.noiseDb = constrain(audio.noiseDb, 20, 95);
  audio.noiseLevel = classifyNoiseLevel(audio.noiseDb);
}

void updateCryAudioWindowFromHop() {
  memmove(cryAudioWindow, cryAudioWindow + CRY_AUDIO_HOP_SAMPLES,
          (kAudioWindowSamples - CRY_AUDIO_HOP_SAMPLES) * sizeof(float));
  for (int i = 0; i < CRY_AUDIO_HOP_SAMPLES; ++i) {
    cryAudioWindow[kAudioWindowSamples - CRY_AUDIO_HOP_SAMPLES + i] = (float)cryI2sRaw[i] / 2147483648.0f;
  }
}

void updateCryDecisionFromModel() {
  if (!audio.cryModelReady) {
    audio.cryProbability = 0.0f;
    audio.speechProbability = 0.0f;
    audio.speechVeto = false;
    audio.cryConfidence = 0;
    audio.cryDetected = 0;
    return;
  }

  computeCryFeatures();
  audio.cryProbability = runCryModel(babyCryInterpreter, babyCryInput, babyCryOutput);
  audio.speechProbability = runCryModel(speechVetoInterpreter, speechVetoInput, speechVetoOutput);
  audio.speechVeto = audio.speechProbability >= kSpeechProbabilityThreshold;

  const bool positive = audio.cryProbability >= kCryProbabilityThreshold && !audio.speechVeto;
  pushCryDecision(positive);
  const int recent = recentCryPositiveCount();
  audio.cryConfidence = constrain((int)roundf(audio.cryProbability * 100.0f), 0, 100);
  audio.cryDetected = (cryRecentCount >= kTemporalWindowCount && recent >= kTemporalTriggerCount) ? 1 : 0;
}

void processAudio() {
  const uint32_t now = millis();
  if (!audio.micReady || now - audio.lastAudioProcessMs < AUDIO_PROCESS_INTERVAL_MS) {
    return;
  }
  audio.lastAudioProcessMs = now;

  if (!readMicrophoneHop()) {
    Serial.println("[AUDIO] I2S read failed");
    return;
  }

  updateNoiseFeaturesFromHop();
  updateCryAudioWindowFromHop();
  updateCryDecisionFromModel();
}

void publishAudioStatus() {
  const uint32_t now = millis();
  if (now - audio.lastAudioPublishMs < AUDIO_PUBLISH_INTERVAL_MS) {
    return;
  }
  audio.lastAudioPublishMs = now;

  // #noiseDb#noiseLevel#
  String noisePayload = "#";
  noisePayload += String(audio.noiseDb);
  noisePayload += "#";
  noisePayload += String(audio.noiseLevel);
  noisePayload += "#";

  // #cryDetected#babyCryConfidence#noiseDb#speechConfidence#speechVeto#modelReady#recentCry#recentWindow#modelDiag#
  String cryPayload = "#";
  cryPayload += String(audio.cryDetected);
  cryPayload += "#";
  cryPayload += String(audio.cryConfidence);
  cryPayload += "#";
  cryPayload += String(audio.noiseDb);
  cryPayload += "#";
  cryPayload += String(constrain((int)roundf(audio.speechProbability * 100.0f), 0, 100));
  cryPayload += "#";
  cryPayload += String(audio.speechVeto ? 1 : 0);
  cryPayload += "#";
  cryPayload += String(audio.cryModelReady ? 1 : 0);
  cryPayload += "#";
  cryPayload += String(recentCryPositiveCount());
  cryPayload += "#";
  cryPayload += String(cryRecentCount);
  cryPayload += "#";
  cryPayload += String(audio.cryModelDiag);
  cryPayload += "#";

  Serial.print("[AUDIO] noise=");
  Serial.print(audio.noiseDb);
  Serial.print(" dB ");
  Serial.print(noiseLabel(audio.noiseLevel));
  Serial.print(", cry=");
  Serial.print(audio.cryDetected ? "YES" : "NO");
  Serial.print(", confidence=");
  Serial.print(audio.cryConfidence);
  Serial.print(", cryProb=");
  Serial.print(audio.cryProbability, 3);
  Serial.print(", speech=");
  Serial.print(audio.speechProbability, 3);
  Serial.print(", veto=");
  Serial.print(audio.speechVeto ? "speech" : "none");
  Serial.print(", zcr=");
  Serial.print(audio.zcr, 3);
  Serial.print(", roughness=");
  Serial.println(audio.roughness, 1);

  publishMqtt(TOPIC_NOISE_LEVEL, noisePayload, true);
  publishMqtt(TOPIC_CRY_STATUS, cryPayload, true);
}

void printOledValueOrDash(uint16_t value, bool valid, const char *unit) {
  if (valid) {
    display.print(value);
  } else {
    display.print("--");
  }
  display.print(" ");
  display.print(unit);
}

bool i2cDeviceFound(TwoWire &bus, uint8_t addr) {
  bus.beginTransmission(addr);
  return bus.endTransmission() == 0;
}

void setupI2cBus(TwoWire &bus, const char *name, int sdaPin, int sclPin) {
  pinMode(sdaPin, INPUT_PULLUP);
  pinMode(sclPin, INPUT_PULLUP);
  bus.begin(sdaPin, sclPin);
  bus.setClock(100000);
  bus.setTimeOut(50);
  delay(120);

  Serial.print("[I2C] ");
  Serial.print(name);
  Serial.print(" ready: SDA=GPIO");
  Serial.print(sdaPin);
  Serial.print(", SCL=GPIO");
  Serial.print(sclPin);
  Serial.println(", clock=100kHz, pullup=internal");
}

void setupI2cBuses() {
  pinMode(OLED_SDA_PIN, INPUT_PULLUP);
  pinMode(OLED_SCL_PIN, INPUT_PULLUP);
  setupI2cBus(oledWire, "OLED bus", OLED_SDA_PIN, OLED_SCL_PIN);
  setupI2cBus(envWire, "ENV bus", ENV_SDA_PIN, ENV_SCL_PIN);

  Serial.println("[I2C] expected OLED bus: OLED 0x3C/0x3D");
  Serial.println("[I2C] expected ENV bus: SHT30 0x44/0x45");
}

void scanI2cBus(TwoWire &bus, const char *name, int sdaPin, int sclPin) {
  Serial.print("[I2C] scan ");
  Serial.print(name);
  Serial.print(" SDA GPIO");
  Serial.print(sdaPin);
  Serial.print(", SCL GPIO");
  Serial.println(sclPin);
  bool foundAny = false;
  for (uint8_t addr = 1; addr < 127; ++addr) {
    if (i2cDeviceFound(bus, addr)) {
      foundAny = true;
      Serial.print("[I2C] found device at 0x");
      if (addr < 16) Serial.print("0");
      Serial.println(addr, HEX);
    }
  }
  if (!foundAny) {
    Serial.print("[I2C] no device found on ");
    Serial.print(name);
    Serial.println(". Check VCC/GND/SDA/SCL.");
  }
}

bool beginOledAt(uint8_t addr) {
  if (!i2cDeviceFound(oledWire, addr)) {
    return false;
  }

  if (!display.begin(SSD1306_SWITCHCAPVCC, addr)) {
    return false;
  }

  oledActiveAddr = addr;
  oledReady = true;
  return true;
}

void setupOled() {
  oledReady = false;

  scanI2cBus(oledWire, "OLED bus", OLED_SDA_PIN, OLED_SCL_PIN);

  oledReady = beginOledAt(OLED_ADDR);
  if (!oledReady && OLED_ADDR != 0x3D) {
    oledReady = beginOledAt(0x3D);
  }
  if (!oledReady && OLED_ADDR != 0x3C) {
    oledReady = beginOledAt(0x3C);
  }

  if (!oledReady) {
    Serial.println("[OLED] init failed. Will retry in loop.");
    return;
  }

  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);
  display.setTextSize(1);
  display.setCursor(0, 0);
  display.println("Infant Guardian");
  display.println("R60ABD1 + ESP32S3");
  display.println();
  display.println("OLED ready");
  display.display();
  Serial.print("[OLED] ready at 0x");
  if (oledActiveAddr < 16) Serial.print("0");
  Serial.println(oledActiveAddr, HEX);
}

void updateOled(bool force = false) {
  if (!oledReady) {
    const uint32_t now = millis();
    if (force || now - lastOledRetryMs >= OLED_RETRY_INTERVAL_MS) {
      lastOledRetryMs = now;
      Serial.println("[OLED] retry init");
      setupOled();
    }
    if (!oledReady) return;
  }

  const uint32_t now = millis();
  if (!force && now - lastOledRefreshMs < OLED_REFRESH_INTERVAL_MS) {
    return;
  }
  lastOledRefreshMs = now;

  const bool heartValid = heartRateLooksValid(vital.heartRate);
  const bool breathValid = breathRateLooksValid(vital.breathRate);
  const bool distanceValid = vital.presence || vital.distanceCm > 0;
  const bool mqttConnected = mqttClient.connected();

  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);
  display.setTextSize(1);

  // Dual-color SSD1306 modules have fixed colors by row:
  // y 0-15 is usually yellow, y 16-63 is blue.
  display.setCursor(0, 0);
  display.print("HR:");
  printOledValueOrDash(vital.heartRate, heartValid, "bpm");

  display.setCursor(0, 8);
  display.print("BR:");
  printOledValueOrDash(vital.breathRate, breathValid, "/min");

  display.setCursor(0, 20);
  display.print("DST:");
  printOledValueOrDash(vital.distanceCm, distanceValid, "cm");

  display.setCursor(0, 32);
  display.print("MOVE: ");
  display.print((int)vital.bodyMove);
  display.print(" level");

  display.drawFastHLine(0, 48, OLED_WIDTH, SSD1306_WHITE);
  display.setCursor(0, 56);
  display.print("NET:");
  display.print(WiFi.status() == WL_CONNECTED ? "W OK" : "W --");
  display.print(" ");
  display.print(mqttConnected ? "M OK" : "M --");

  display.display();
}

const char *wifiStatusText(wl_status_t status) {
  switch (status) {
    case WL_IDLE_STATUS: return "IDLE";
    case WL_NO_SSID_AVAIL: return "SSID_NOT_FOUND";
    case WL_SCAN_COMPLETED: return "SCAN_COMPLETED";
    case WL_CONNECTED: return "CONNECTED";
    case WL_CONNECT_FAILED: return "CONNECT_FAILED";
    case WL_CONNECTION_LOST: return "CONNECTION_LOST";
    case WL_DISCONNECTED: return "DISCONNECTED";
    default: return "UNKNOWN";
  }
}

const char *mqttStateText(int state) {
  switch (state) {
    case MQTT_CONNECTION_TIMEOUT: return "CONNECTION_TIMEOUT";
    case MQTT_CONNECTION_LOST: return "CONNECTION_LOST";
    case MQTT_CONNECT_FAILED: return "CONNECT_FAILED";
    case MQTT_DISCONNECTED: return "DISCONNECTED";
    case MQTT_CONNECTED: return "CONNECTED";
    case MQTT_CONNECT_BAD_PROTOCOL: return "BAD_PROTOCOL";
    case MQTT_CONNECT_BAD_CLIENT_ID: return "BAD_CLIENT_ID";
    case MQTT_CONNECT_UNAVAILABLE: return "SERVER_UNAVAILABLE";
    case MQTT_CONNECT_BAD_CREDENTIALS: return "BAD_CREDENTIALS";
    case MQTT_CONNECT_UNAUTHORIZED: return "UNAUTHORIZED";
    default: return "UNKNOWN";
  }
}

void setStatusLed(bool on) {
  if (STATUS_LED_PIN < 0) return;
  digitalWrite(STATUS_LED_PIN, on ? HIGH : LOW);
}

void printNetworkStatus(bool force = false) {
  const uint32_t now = millis();
  if (!force && now - lastNetworkPrintMs < NETWORK_PRINT_INTERVAL_MS) {
    return;
  }
  lastNetworkPrintMs = now;

  const wl_status_t wifiStatus = WiFi.status();
  Serial.print("[NET] WiFi=");
  Serial.print(wifiStatusText(wifiStatus));

  if (wifiStatus == WL_CONNECTED) {
    Serial.print(", SSID=");
    Serial.print(WiFi.SSID());
    Serial.print(", IP=");
    Serial.print(WiFi.localIP());
    Serial.print(", RSSI=");
    Serial.print(WiFi.RSSI());
    Serial.print(" dBm");
  }

  Serial.print(", MQTT=");
  Serial.print(mqttClient.connected() ? "CONNECTED" : "DISCONNECTED");
  Serial.print(", MQTT_STATE=");
  Serial.print(mqttStateText(mqttClient.state()));
  Serial.print("(");
  Serial.print(mqttClient.state());
  Serial.println(")");
}

void setupWifi() {
  Serial.print("[WiFi] connecting to ");
  Serial.println(WIFI_SSID);
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  const uint32_t startMs = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - startMs < 20000) {
    delay(300);
    Serial.print(".");
  }
  Serial.println();

  if (WiFi.status() == WL_CONNECTED) {
    Serial.print("[WiFi] connected, IP=");
    Serial.println(WiFi.localIP());
    Serial.print("[WiFi] RSSI=");
    Serial.print(WiFi.RSSI());
    Serial.println(" dBm");
  } else {
    Serial.println("[WiFi] connect timeout, will retry in loop");
  }
  printNetworkStatus(true);
}

bool reconnectMqtt() {
  if (WiFi.status() != WL_CONNECTED) return false;
  if (mqttClient.connected()) return true;

  Serial.print("[MQTT] connecting to Bemfa... ");
  const bool ok = mqttClient.connect(MQTT_CLIENT_ID, "", "");
  Serial.println(ok ? "OK" : "FAIL");
  if (!ok) {
    Serial.print("[MQTT] state=");
    Serial.print(mqttClient.state());
    Serial.print(" ");
    Serial.println(mqttStateText(mqttClient.state()));
  }
  if (ok) {
    publishMqtt(TOPIC_RADAR_STATUS, "#0#0#0#0#0#0#", true);
    publishMqtt(TOPIC_NOISE_LEVEL, "#0#0#", true);
    publishMqtt(TOPIC_CRY_STATUS, "#0#0#0#0#0#0#0#0#0#", true);
    publishMqtt(TOPIC_ENV_STATUS, "#-999#-1#0#0#", true);
  }
  printNetworkStatus(true);
  return ok;
}

void keepNetworkAlive() {
  if (WiFi.status() != WL_CONNECTED) {
    setStatusLed((millis() / 250) % 2);
    static uint32_t lastWifiRetryMs = 0;
    if (millis() - lastWifiRetryMs > 10000) {
      lastWifiRetryMs = millis();
      setupWifi();
    }
    printNetworkStatus();
    return;
  }

  if (!mqttClient.connected()) {
    setStatusLed((millis() / 800) % 2);
    if (millis() - lastMqttReconnectAttemptMs > 3000) {
      lastMqttReconnectAttemptMs = millis();
      reconnectMqtt();
    }
  } else {
    setStatusLed(true);
    mqttClient.loop();
  }
  printNetworkStatus();
}

uint8_t frameChecksum(const uint8_t *buf, size_t count) {
  uint16_t sum = 0;
  for (size_t i = 0; i < count; ++i) {
    sum += buf[i];
  }
  return (uint8_t)(sum & 0xFF);
}

void sendCommand(uint8_t control, uint8_t command, const uint8_t *data, uint16_t dataLen) {
  uint8_t out[64];
  if (dataLen > sizeof(out) - 9) {
    return;
  }

  out[0] = 0x53;
  out[1] = 0x59;
  out[2] = control;
  out[3] = command;
  out[4] = (uint8_t)(dataLen >> 8);
  out[5] = (uint8_t)(dataLen & 0xFF);
  for (uint16_t i = 0; i < dataLen; ++i) {
    out[6 + i] = data[i];
  }
  out[6 + dataLen] = frameChecksum(out, 6 + dataLen);
  out[7 + dataLen] = 0x54;
  out[8 + dataLen] = 0x43;

  Serial1.write(out, 9 + dataLen);
}

void sendCommand1(uint8_t control, uint8_t command, uint8_t value) {
  sendCommand(control, command, &value, 1);
}

void printHexBytes(const uint8_t *data, uint16_t len) {
  for (uint16_t i = 0; i < len; ++i) {
    if (data[i] < 0x10) {
      Serial.print('0');
    }
    Serial.print(data[i], HEX);
    if (i + 1 < len) {
      Serial.print(' ');
    }
  }
}

bool waveHasSignal(const uint8_t *data, uint16_t len) {
  if (len == 0) {
    return false;
  }

  uint8_t minValue = data[0];
  uint8_t maxValue = data[0];
  for (uint16_t i = 1; i < len; ++i) {
    if (data[i] < minValue) {
      minValue = data[i];
    }
    if (data[i] > maxValue) {
      maxValue = data[i];
    }
  }

  // A useful wave must change over the five samples. Flat 80 80... or FD FD... is not valid.
  return (maxValue - minValue) >= 2;
}

void waveRange(const uint8_t *data, uint16_t len, uint8_t &minValue, uint8_t &maxValue) {
  if (len == 0) {
    minValue = 0;
    maxValue = 0;
    return;
  }

  minValue = data[0];
  maxValue = data[0];
  for (uint16_t i = 1; i < len; ++i) {
    if (data[i] < minValue) {
      minValue = data[i];
    }
    if (data[i] > maxValue) {
      maxValue = data[i];
    }
  }
}

const char *breathStatusText(uint8_t status) {
  switch (status) {
    case 0x01: return "normal";
    case 0x02: return "too high";
    case 0x03: return "too low";
    case 0x04: return "none";
    default: return "unknown";
  }
}

void handleFrame(const uint8_t *frame, size_t len) {
  const uint8_t control = frame[2];
  const uint8_t command = frame[3];
  const uint16_t dataLen = ((uint16_t)frame[4] << 8) | frame[5];
  const uint8_t *data = frame + 6;

  if (control == 0x81 && (command == 0x02 || command == 0x82) && dataLen >= 1) {
    vital.breathRate = data[0];
    vital.lastBreathMs = millis();
    markStatusDirty();
    Serial.print("[BREATH] rate=");
    Serial.print(vital.breathRate);
    Serial.println(" times/min");
    return;
  }

  if (control == 0x85 && (command == 0x02 || command == 0x82) && dataLen >= 1) {
    vital.heartRate = data[0];
    vital.lastHeartMs = millis();
    markStatusDirty();
    Serial.print("[HEART] rate=");
    Serial.print(vital.heartRate);
    Serial.println(" bpm");
    return;
  }

  if (control == 0x81 && (command == 0x01 || command == 0x81) && dataLen >= 1) {
    vital.breathStatus = data[0];
    Serial.print("[BREATH] status=");
    Serial.print(breathStatusText(vital.breathStatus));
    Serial.print(" (0x");
    Serial.print(vital.breathStatus, HEX);
    Serial.println(')');
    return;
  }

  if (control == 0x80 && (command == 0x01 || command == 0x81) && dataLen >= 1) {
    vital.presence = data[0];
    vital.lastPresenceMs = millis();
    markStatusDirty();
    Serial.print("[PRESENCE] ");
    Serial.println(vital.presence ? "person detected" : "no person");
    return;
  }

  if (control == 0x80 && (command == 0x02 || command == 0x82) && dataLen >= 1) {
    vital.motion = data[0];
    Serial.print("[MOTION] state=");
    Serial.println(vital.motion);
    return;
  }

  if (control == 0x80 && (command == 0x03 || command == 0x83) && dataLen >= 1) {
    vital.bodyMove = data[0];
    markStatusDirty();
    Serial.print("[BODY MOVE] value=");
    Serial.println(vital.bodyMove);
    return;
  }

  if (control == 0x80 && (command == 0x04 || command == 0x84) && dataLen >= 2) {
    vital.distanceCm = ((uint16_t)data[0] << 8) | data[1];
    vital.lastDistanceMs = millis();
    markStatusDirty();
    Serial.print("[DISTANCE] ");
    Serial.print(vital.distanceCm);
    Serial.println(" cm");
    return;
  }

  if (control == 0x81 && (command == 0x05 || command == 0x85) && dataLen > 0) {
    waveRange(data, dataLen, vital.breathWaveMin, vital.breathWaveMax);
    vital.breathWaveActive = waveHasSignal(data, dataLen);
    markStatusDirty();
    publishMqtt(TOPIC_BREATH_WAVE, formatWavePayload(data, dataLen));
    Serial.print("[BREATH WAVE] ");
    printHexBytes(data, dataLen);
    Serial.print(" range=");
    Serial.print(vital.breathWaveMin);
    Serial.print("-");
    Serial.print(vital.breathWaveMax);
    Serial.print(vital.breathWaveActive ? " signal=YES" : " signal=NO");
    Serial.println();
    return;
  }

  if (control == 0x85 && (command == 0x05 || command == 0x85) && dataLen > 0) {
    waveRange(data, dataLen, vital.heartWaveMin, vital.heartWaveMax);
    vital.heartWaveActive = waveHasSignal(data, dataLen);
    markStatusDirty();
    publishMqtt(TOPIC_HEART_WAVE, formatWavePayload(data, dataLen));
    Serial.print("[HEART WAVE] ");
    printHexBytes(data, dataLen);
    Serial.print(" range=");
    Serial.print(vital.heartWaveMin);
    Serial.print("-");
    Serial.print(vital.heartWaveMax);
    Serial.print(vital.heartWaveActive ? " signal=YES" : " signal=NO");
    Serial.println();
    return;
  }

  Serial.print("[FRAME] control=0x");
  Serial.print(control, HEX);
  Serial.print(" command=0x");
  Serial.print(command, HEX);
  Serial.print(" data=");
  printHexBytes(data, dataLen);
  Serial.println();
}

void parseRadarByte(uint8_t b) {
  if (rxLen == 0 && b != 0x53) {
    return;
  }

  if (rxLen == 1 && b != 0x59) {
    rxLen = (b == 0x53) ? 1 : 0;
    return;
  }

  if (rxLen >= sizeof(rxFrame)) {
    rxLen = 0;
    return;
  }

  rxFrame[rxLen++] = b;

  if (rxLen < 6) {
    return;
  }

  const uint16_t dataLen = ((uint16_t)rxFrame[4] << 8) | rxFrame[5];
  const size_t totalLen = 9 + dataLen;

  if (totalLen > sizeof(rxFrame)) {
    rxLen = 0;
    return;
  }

  if (rxLen < totalLen) {
    return;
  }

  const bool tailOk = rxFrame[totalLen - 2] == 0x54 && rxFrame[totalLen - 1] == 0x43;
  const uint8_t expectedSum = frameChecksum(rxFrame, 6 + dataLen);
  const bool checksumOk = rxFrame[6 + dataLen] == expectedSum;

  if (tailOk && checksumOk) {
    handleFrame(rxFrame, totalLen);
  } else {
    Serial.print("[BAD FRAME] ");
    printHexBytes(rxFrame, totalLen);
    Serial.println();
  }

  rxLen = 0;
}

void readRadar() {
  while (Serial1.available() > 0) {
    parseRadarByte((uint8_t)Serial1.read());
  }
}

void configureRadar() {
  Serial.println("[RADAR] enabling reports");

  sendCommand1(0x80, 0x00, 0x01);  // presence detection on
  delay(80);
  sendCommand1(0x81, 0x00, 0x01);  // breath detection on
  delay(80);
  sendCommand1(0x85, 0x00, 0x01);  // heart detection on
  delay(80);

  if (ENABLE_WAVE_REPORT) {
    sendCommand1(0x81, 0x0C, 0x01);  // breath wave report on
    delay(80);
    sendCommand1(0x85, 0x0A, 0x01);  // heart wave report on
    delay(80);
  }
}

void queryRates() {
  const uint8_t queryValue = 0x0F;
  sendCommand(0x80, 0x81, &queryValue, 1);  // query presence
  delay(30);
  sendCommand(0x80, 0x84, &queryValue, 1);  // query distance
  delay(30);
  sendCommand(0x80, 0x83, &queryValue, 1);  // query body movement
  delay(30);
  sendCommand(0x81, 0x82, &queryValue, 1);  // query breath rate
  delay(30);
  sendCommand(0x85, 0x82, &queryValue, 1);  // query heart rate
}

void printSummary() {
  static uint32_t lastPrintMs = 0;
  const uint32_t now = millis();
  if (now - lastPrintMs < 5000) {
    return;
  }
  lastPrintMs = now;

  Serial.print("[SUMMARY] breath=");
  Serial.print(vital.breathRate);
  Serial.print(" times/min, heart=");
  Serial.print(vital.heartRate);
  Serial.print(" bpm, presence=");
  Serial.print(vital.presence);
  Serial.print(", distance=");
  Serial.print(vital.distanceCm);
  Serial.print(" cm");
  Serial.print(", bodyMove=");
  Serial.print(vital.bodyMove);
  Serial.print(", breathWave=");
  Serial.print(vital.breathWaveActive ? "OK" : "FLAT");
  Serial.print("(");
  Serial.print(vital.breathWaveMin);
  Serial.print("-");
  Serial.print(vital.breathWaveMax);
  Serial.print(")");
  Serial.print(", heartWave=");
  Serial.print(vital.heartWaveActive ? "OK" : "FLAT");
  Serial.print("(");
  Serial.print(vital.heartWaveMin);
  Serial.print("-");
  Serial.print(vital.heartWaveMax);
  Serial.print(")");

  const bool vitalLooksValid = vitalDataValid();
  Serial.print(", valid=");
  Serial.println(vitalLooksValid ? "YES" : "NO - keep still in front of radar");
}

void publishRadarStatus() {
  const uint32_t now = millis();
  if (!statusDirty && now - lastStatusPublishMs < STATUS_PUBLISH_INTERVAL_MS) {
    return;
  }
  lastStatusPublishMs = now;
  statusDirty = false;

  const bool vitalLooksValid = vitalDataValid();

  // Unified cloud payload:
  // #heartRate#breathRate#distanceCm#bodyMoveAmplitude#presence#valid#
  String payload = "#";
  payload += String((int)vital.heartRate);
  payload += "#";
  payload += String((int)vital.breathRate);
  payload += "#";
  payload += String((int)vital.distanceCm);
  payload += "#";
  payload += String((int)vital.bodyMove);
  payload += "#";
  payload += String((int)vital.presence);
  payload += "#";
  payload += String(vitalLooksValid ? 1 : 0);
  payload += "#";
  Serial.print("[STATUS] heart=");
  Serial.print((int)vital.heartRate);
  Serial.print(", breath=");
  Serial.print((int)vital.breathRate);
  Serial.print(", distance=");
  Serial.print((int)vital.distanceCm);
  Serial.print(", bodyMove=");
  Serial.print((int)vital.bodyMove);
  Serial.print(", presence=");
  Serial.print((int)vital.presence);
  Serial.print(", valid=");
  Serial.println(vitalLooksValid ? 1 : 0);
  publishMqtt(TOPIC_RADAR_STATUS, payload, true);
}

void setup() {
  forceBuzzerSilentPin();
  Serial.begin(115200);
  delay(500);

  if (STATUS_LED_PIN >= 0) {
    pinMode(STATUS_LED_PIN, OUTPUT);
    setStatusLed(false);
  }

  Serial.println();
  Serial.println("R60ABD1 ESP32-S3 reader starting");
  Serial.print("[FW] ");
  Serial.println(FIRMWARE_VERSION);
  setupBuzzer();
  commandBuzzer(false, "setup-force-off");
  setupStatusPixel();
  Serial.print("Radar UART: RX GPIO");
  Serial.print(RADAR_RX_PIN);
  Serial.print(", TX GPIO");
  Serial.print(RADAR_TX_PIN);
  Serial.print(", baud ");
  Serial.println(RADAR_BAUD);

  setupI2cBuses();
  setupOled();
  updateOled(true);
  setupEnvironmentSensors();
  setupMicrophone();

  Serial1.setRxBufferSize(1024);
  Serial1.begin(RADAR_BAUD, SERIAL_8N1, RADAR_RX_PIN, RADAR_TX_PIN);
  delay(1000);

  mqttClient.setServer(MQTT_SERVER, MQTT_PORT);
  mqttClient.setKeepAlive(60);
  mqttClient.setBufferSize(256);
  setupWifi();
  reconnectMqtt();
  printNetworkStatus(true);

  configureRadar();
  queryRates();
  updateOled(true);
}

void loop() {
  keepNetworkAlive();
  readRadar();
  processAudio();
  readEnvironmentSensors();

  const uint32_t now = millis();
  if (now - lastQueryMs >= QUERY_INTERVAL_MS) {
    lastQueryMs = now;
    queryRates();
  }

  printSummary();
  publishRadarStatus();
  publishAudioStatus();
  publishEnvironmentStatus();
  updateOled();
  updateStatusPixel();
  updateBuzzer();
  delay(1);
}
