#pragma once

// Copy to wifi_secrets.h (gitignored) and fill local values.
// Do not commit real SSID/password/UID.

#ifndef APP_WIFI_SSID
#define APP_WIFI_SSID "CHANGE_ME_WIFI_SSID"
#endif

#ifndef APP_WIFI_PASSWORD
#define APP_WIFI_PASSWORD "CHANGE_ME_WIFI_PASSWORD"
#endif

#ifndef APP_MQTT_SERVER
#define APP_MQTT_SERVER "mqtt.bemfa.com"
#endif

#ifndef APP_MQTT_PORT
#define APP_MQTT_PORT 9501
#endif

#ifndef APP_MQTT_CLIENT_ID
#define APP_MQTT_CLIENT_ID "CHANGE_ME_BEMFA_UID"
#endif

#ifndef APP_MQTT_TOPIC_POSTURE
#define APP_MQTT_TOPIC_POSTURE "r1203b1posture"
#endif

// Local PC gateway running esp32/testpro3_collect/collectdata_esp32.py.
// With a Windows mobile hotspot this is usually 192.168.137.1.
#ifndef APP_GATEWAY_IP
#define APP_GATEWAY_IP "192.168.137.1"
#endif

#ifndef APP_GATEWAY_PORT
#define APP_GATEWAY_PORT 9101
#endif
