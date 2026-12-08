#include <WiFi.h>
#include <HTTPClient.h>
#include <Wire.h>
#include "esp_sleep.h"
#include "MAX30105.h"

const char* WIFI_SSID = "John Wick";
const char* WIFI_PASSWORD = "12344321";
const char* SERVER_IP = "10.254.29.59";
const uint16_t SERVER_PORT = 8765;
const char* DEVICE_ID = "bdt-node-01";

const int PIN_ECG = 34;
const int PIN_RESP = 35;
const int PIN_BATT = 32;
const int PIN_LO_PLUS = 25;
const int PIN_LO_MINUS = 26;
const int PIN_SDA = 21;
const int PIN_SCL = 22;
const int PIN_LED_GREEN = 18;
const int PIN_LED_RED = 19;

const uint32_t ECG_FS = 250;
const uint32_t RESP_FS = 25;
const uint32_t PPG_FS = 100;
const uint32_t SEND_PERIOD_MS = 200;
const float BATT_WARN_V = 3.5f;
const float BATT_STOP_V = 3.3f;
const float BATT_PRESENT_V = 2.5f;

const int ECG_Q_LEN = 1000;
const int RESP_Q_LEN = 120;
const int PPG_Q_LEN = 400;

struct EcgSample {
  uint32_t t;
  int16_t mv;
  uint8_t lo;
};

struct RespSample {
  uint32_t t;
  int16_t mv;
};

struct PpgSample {
  uint32_t t;
  uint32_t ir;
  uint32_t red;
};

QueueHandle_t ecgQueue;
QueueHandle_t respQueue;
QueueHandle_t ppgQueue;

MAX30105 ppgSensor;

volatile bool ppgOk = false;
volatile bool lastLeadsOff = true;
volatile float battVolts = 0.0f;
volatile uint32_t droppedSamples = 0;
volatile uint32_t lastSendOkMs = 0;
volatile int lastHttpCode = 0;

EcgSample ecgBuf[ECG_Q_LEN];
RespSample respBuf[RESP_Q_LEN];
PpgSample ppgBuf[PPG_Q_LEN];

uint32_t packetSeq = 0;

float readBatteryVolts() {
  uint32_t sum = 0;
  for (int i = 0; i < 8; i++) {
    sum += analogReadMilliVolts(PIN_BATT);
  }
  return 2.0f * ((float)sum / 8.0f) / 1000.0f;
}

void analogTask(void* arg) {
  TickType_t lastWake = xTaskGetTickCount();
  const TickType_t period = pdMS_TO_TICKS(1000 / ECG_FS);
  const uint32_t respDiv = ECG_FS / RESP_FS;
  uint32_t n = 0;
  for (;;) {
    vTaskDelayUntil(&lastWake, period);
    uint32_t now = millis();

    EcgSample e;
    e.t = now;
    e.lo = (digitalRead(PIN_LO_PLUS) == HIGH || digitalRead(PIN_LO_MINUS) == HIGH) ? 1 : 0;
    e.mv = (int16_t)analogReadMilliVolts(PIN_ECG);
    lastLeadsOff = (e.lo == 1);
    if (xQueueSend(ecgQueue, &e, 0) != pdTRUE) {
      droppedSamples++;
    }

    if (n % respDiv == 0) {
      RespSample r;
      r.t = now;
      r.mv = (int16_t)analogReadMilliVolts(PIN_RESP);
      if (xQueueSend(respQueue, &r, 0) != pdTRUE) {
        droppedSamples++;
      }
    }

    if (n % ECG_FS == 0) {
      float v = readBatteryVolts();
      float prev = battVolts;
      battVolts = (prev < 0.1f || v < 0.1f) ? v : prev * 0.7f + v * 0.3f;
    }

    n++;
  }
}

void ppgTask(void* arg) {
  Wire.begin(PIN_SDA, PIN_SCL);
  uint32_t lastSampleMs = 0;
  for (;;) {
    if (!ppgOk) {
      if (ppgSensor.begin(Wire, I2C_SPEED_FAST)) {
        ppgSensor.setup(0x1F, 4, 2, 400, 411, 4096);
        ppgOk = true;
        lastSampleMs = millis();
        Serial.println("MAX30102 found");
      } else {
        vTaskDelay(pdMS_TO_TICKS(2000));
        continue;
      }
    }

    ppgSensor.check();
    while (ppgSensor.available()) {
      PpgSample p;
      p.t = millis();
      p.ir = ppgSensor.getFIFOIR();
      p.red = ppgSensor.getFIFORed();
      ppgSensor.nextSample();
      lastSampleMs = p.t;
      if (xQueueSend(ppgQueue, &p, 0) != pdTRUE) {
        droppedSamples++;
      }
    }

    if (millis() - lastSampleMs > 2000) {
      ppgOk = false;
      Serial.println("MAX30102 lost, retrying");
    }

    vTaskDelay(pdMS_TO_TICKS(4));
  }
}

void buildBody(String& body, int nE, int nR, int nP) {
  body = "";
  body += "{\"id\":\"";
  body += DEVICE_ID;
  body += "\",\"seq\":";
  body += packetSeq;
  body += ",\"ms\":";
  body += (uint32_t)millis();
  body += ",\"batt_v\":";
  body += String((float)battVolts, 3);
  body += ",\"rssi\":";
  body += (int)WiFi.RSSI();
  body += ",\"ppg_ok\":";
  body += ppgOk ? "true" : "false";
  body += ",\"dropped\":";
  body += (uint32_t)droppedSamples;
  body += ",\"fs\":{\"ecg\":";
  body += ECG_FS;
  body += ",\"resp\":";
  body += RESP_FS;
  body += ",\"ppg\":";
  body += PPG_FS;
  body += "}";

  body += ",\"ecg_t\":[";
  if (nE > 0) {
    body += ecgBuf[0].t;
    body += ",";
    body += ecgBuf[nE - 1].t;
  }
  body += "],\"ecg\":[";
  for (int i = 0; i < nE; i++) {
    if (i) body += ',';
    body += (int)ecgBuf[i].mv;
  }
  body += "],\"lo\":\"";
  for (int i = 0; i < nE; i++) {
    body += ecgBuf[i].lo ? '1' : '0';
  }
  body += "\"";

  body += ",\"resp_t\":[";
  if (nR > 0) {
    body += respBuf[0].t;
    body += ",";
    body += respBuf[nR - 1].t;
  }
  body += "],\"resp\":[";
  for (int i = 0; i < nR; i++) {
    if (i) body += ',';
    body += (int)respBuf[i].mv;
  }
  body += "]";

  body += ",\"ppg_t\":[";
  if (nP > 0) {
    body += ppgBuf[0].t;
    body += ",";
    body += ppgBuf[nP - 1].t;
  }
  body += "],\"ir\":[";
  for (int i = 0; i < nP; i++) {
    if (i) body += ',';
    body += ppgBuf[i].ir;
  }
  body += "],\"red\":[";
  for (int i = 0; i < nP; i++) {
    if (i) body += ',';
    body += ppgBuf[i].red;
  }
  body += "]}";
}

void netTask(void* arg) {
  WiFiClient client;
  HTTPClient http;
  http.setReuse(true);
  http.setConnectTimeout(2000);
  http.setTimeout(2000);
  String url = String("http://") + SERVER_IP + ":" + String(SERVER_PORT) + "/ingest";
  String body;
  body.reserve(16384);
  TickType_t lastWake = xTaskGetTickCount();

  for (;;) {
    vTaskDelayUntil(&lastWake, pdMS_TO_TICKS(SEND_PERIOD_MS));
    if (WiFi.status() != WL_CONNECTED) {
      continue;
    }

    int nE = 0;
    int nR = 0;
    int nP = 0;
    while (nE < ECG_Q_LEN && xQueueReceive(ecgQueue, &ecgBuf[nE], 0) == pdTRUE) nE++;
    while (nR < RESP_Q_LEN && xQueueReceive(respQueue, &respBuf[nR], 0) == pdTRUE) nR++;
    while (nP < PPG_Q_LEN && xQueueReceive(ppgQueue, &ppgBuf[nP], 0) == pdTRUE) nP++;

    buildBody(body, nE, nR, nP);

    int code = -1;
    if (http.begin(client, url)) {
      http.addHeader("Content-Type", "application/json");
      code = http.POST(body);
      http.end();
    }
    lastHttpCode = code;
    if (code == 200) {
      lastSendOkMs = millis();
    }
    packetSeq++;
  }
}

void shutdownLowBattery(float v) {
  Serial.printf("Battery %.2f V is below %.2f V. Going to deep sleep. Switch OFF and charge.\n", v, BATT_STOP_V);
  WiFi.disconnect(true);
  WiFi.mode(WIFI_OFF);
  digitalWrite(PIN_LED_GREEN, LOW);
  for (int i = 0; i < 15; i++) {
    digitalWrite(PIN_LED_RED, i % 2 ? LOW : HIGH);
    delay(200);
  }
  digitalWrite(PIN_LED_RED, LOW);
  esp_deep_sleep_start();
}

void startWifi() {
  WiFi.disconnect();
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
}

void setup() {
  Serial.begin(115200);
  delay(300);
  Serial.println();
  Serial.println("Bio-Digital Twin node starting");

  pinMode(PIN_LED_GREEN, OUTPUT);
  pinMode(PIN_LED_RED, OUTPUT);
  pinMode(PIN_LO_PLUS, INPUT);
  pinMode(PIN_LO_MINUS, INPUT);
  digitalWrite(PIN_LED_GREEN, HIGH);
  digitalWrite(PIN_LED_RED, HIGH);
  delay(300);
  digitalWrite(PIN_LED_GREEN, LOW);
  digitalWrite(PIN_LED_RED, LOW);

  analogReadResolution(12);
  analogSetAttenuation(ADC_11db);

  ecgQueue = xQueueCreate(ECG_Q_LEN, sizeof(EcgSample));
  respQueue = xQueueCreate(RESP_Q_LEN, sizeof(RespSample));
  ppgQueue = xQueueCreate(PPG_Q_LEN, sizeof(PpgSample));

  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.printf("Connecting to Wi-Fi \"%s\"\n", WIFI_SSID);
  Serial.printf("Sending to http://%s:%u/ingest\n", SERVER_IP, SERVER_PORT);

  xTaskCreatePinnedToCore(analogTask, "analog", 4096, NULL, 5, NULL, 1);
  xTaskCreatePinnedToCore(ppgTask, "ppg", 4096, NULL, 3, NULL, 1);
  xTaskCreatePinnedToCore(netTask, "net", 8192, NULL, 2, NULL, 0);
}

void loop() {
  static uint32_t lastPrint = 0;
  static uint32_t lastBattCheck = 0;
  static uint32_t wifiDownSince = 0;
  static uint32_t lowCount = 0;
  static bool wasConnected = false;

  uint32_t now = millis();
  bool wifiOk = WiFi.status() == WL_CONNECTED;

  if (wifiOk && !wasConnected) {
    Serial.print("Wi-Fi connected, ESP32 IP: ");
    Serial.println(WiFi.localIP());
  }
  wasConnected = wifiOk;

  if (wifiOk) {
    wifiDownSince = 0;
  } else if (wifiDownSince == 0) {
    wifiDownSince = now;
  } else if (now - wifiDownSince > 20000) {
    Serial.println("Wi-Fi not connecting, retrying");
    startWifi();
    wifiDownSince = now;
  }

  uint32_t okMs = lastSendOkMs;
  bool pcOk = wifiOk && okMs != 0 && (int32_t)(now - okMs) < 1500;
  bool slowBlink = (now / 500) % 2;
  bool fastBlink = (now / 100) % 2;

  float bv = battVolts;
  bool onBattery = bv > BATT_PRESENT_V;
  bool battLow = onBattery && bv < BATT_WARN_V;

  if (!wifiOk) {
    digitalWrite(PIN_LED_GREEN, slowBlink ? HIGH : LOW);
  } else if (pcOk) {
    digitalWrite(PIN_LED_GREEN, HIGH);
  } else {
    digitalWrite(PIN_LED_GREEN, fastBlink ? HIGH : LOW);
  }

  if (battLow) {
    digitalWrite(PIN_LED_RED, fastBlink ? HIGH : LOW);
  } else {
    digitalWrite(PIN_LED_RED, lastLeadsOff ? HIGH : LOW);
  }

  if (now - lastBattCheck >= 1000) {
    lastBattCheck = now;
    if (onBattery && bv < BATT_STOP_V) {
      lowCount++;
    } else {
      lowCount = 0;
    }
    if (lowCount >= 10) {
      shutdownLowBattery(bv);
    }
  }

  if (now - lastPrint >= 2000) {
    lastPrint = now;
    Serial.printf("wifi=%s pc=%s http=%d batt=%s%.2fV leads=%s ppg=%s dropped=%u\n",
                  wifiOk ? "ok" : "down",
                  pcOk ? "ok" : "no",
                  (int)lastHttpCode,
                  onBattery ? "" : "USB/",
                  bv,
                  lastLeadsOff ? "OFF" : "on",
                  ppgOk ? "ok" : "missing",
                  (unsigned)droppedSamples);
  }

  delay(20);
}
