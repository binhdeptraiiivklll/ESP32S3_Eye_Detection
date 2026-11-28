#include <Arduino.h>
#include <WiFi.h>
#include "esp_camera.h"
#include "esp_http_server.h"
#include <voquocbinh123-project-1_inferencing.h>

const char* ssid = "DINH TUAN";
const char* password = "0913432666";

#define PWDN_GPIO_NUM  -1
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM  15
#define SIOD_GPIO_NUM  4
#define SIOC_GPIO_NUM  5
#define Y9_GPIO_NUM    16
#define Y8_GPIO_NUM    17
#define Y7_GPIO_NUM    18
#define Y6_GPIO_NUM    12
#define Y5_GPIO_NUM    10
#define Y4_GPIO_NUM    8
#define Y3_GPIO_NUM    9
#define Y2_GPIO_NUM    11
#define VSYNC_GPIO_NUM 6
#define HREF_GPIO_NUM  7
#define PCLK_GPIO_NUM  13

static float features[EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE];
static uint8_t gray_buf[96 * 96];
volatile float current_close = 0.0f;
volatile float current_open = 0.0f;
volatile bool new_frame_ready = false;
SemaphoreHandle_t frame_mutex;

int raw_feature_get_data(size_t offset, size_t length, float *out_ptr) {
    memcpy(out_ptr, features + offset, length * sizeof(float));
    return 0;
}

void ai_task(void *pvParameters) {
    while (true) {
        if (new_frame_ready && xSemaphoreTake(frame_mutex, portMAX_DELAY) == pdTRUE) {
            for (int y = 0; y < 32; y++) {
                int src_y = y * 3;
                for (int x = 0; x < 32; x++) {
                    int src_x = x * 3;
                    uint8_t gray = gray_buf[src_y * 96 + src_x];
                    uint32_t pixel_rgb = ((uint32_t)gray << 16) | ((uint32_t)gray << 8) | (uint32_t)gray;
                    features[y * 32 + x] = (float)pixel_rgb;
                }
            }
            new_frame_ready = false;
            xSemaphoreGive(frame_mutex);

            ei_impulse_result_t result = { 0 };
            signal_t features_signal;
            features_signal.total_length = EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE;
            features_signal.get_data = &raw_feature_get_data;
            if (run_classifier(&features_signal, &result, false) == EI_IMPULSE_OK) {
                for (uint16_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
                    if (strcmp(ei_classifier_inferencing_categories[i], "close") == 0) current_close = result.classification[i].value;
                    else if (strcmp(ei_classifier_inferencing_categories[i], "open") == 0) current_open = result.classification[i].value;
                }
            }
        }
        vTaskDelay(pdMS_TO_TICKS(30));
    }
}

static esp_err_t index_handler(httpd_req_t *req) {
    const char* html = R"rawliteral(
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ESP32-S3 Eye Detection</title>
  <style>
    body { font-family: Arial; text-align: center; background: #111; color: #fff; margin: 0; padding: 20px; }
    img { width: 320px; height: 320px; border: 4px solid #333; border-radius: 12px; object-fit: cover; }
    #status { font-size: 28px; font-weight: bold; margin: 20px auto; padding: 15px; width: 300px; border-radius: 10px; }
    .open { background: #1b5e20; color: #a5d6a7; border: 2px solid #4caf50; }
    .close { background: #b71c1c; color: #ffcdd2; border: 2px solid #f44336; }
  </style>
</head>
<body>
  <h2>ESP32-S3 Camera & AI</h2>
  <img id="stream" src="">
  <div id="status" class="open">Dang tai...</div>
  <script>
    document.getElementById('stream').src = window.location.protocol + "//" + window.location.hostname + ":81/stream";
    async function pollStatus() {
      try {
        const r = await fetch('/status');
        const d = await r.json();
        const el = document.getElementById('status');
        if (d.close > 0.7) {
          el.className = 'close';
          el.innerText = 'NHAM MAT (' + (d.close * 100).toFixed(1) + '%)';
        } else {
          el.className = 'open';
          el.innerText = 'MO MAT (' + (d.open * 100).toFixed(1) + '%)';
        }
      } catch (e) {}
      setTimeout(pollStatus, 150);
    }
    pollStatus();
  </script>
</body>
</html>
)rawliteral";
    httpd_resp_set_type(req, "text/html");
    return httpd_resp_send(req, html, strlen(html));
}

static esp_err_t status_handler(httpd_req_t *req) {
    char json[64];
    snprintf(json, sizeof(json), "{\"close\":%.3f,\"open\":%.3f}", current_close, current_open);
    httpd_resp_set_type(req, "application/json");
    return httpd_resp_send(req, json, strlen(json));
}

static esp_err_t stream_handler(httpd_req_t *req) {
    camera_fb_t *fb = NULL;
    esp_err_t res = ESP_OK;
    uint8_t *jpg_buf = NULL;
    size_t jpg_len = 0;
    char part_buf[64];

    res = httpd_resp_set_type(req, "multipart/x-mixed-replace;boundary=frame");
    if (res != ESP_OK) return res;

    while (true) {
        fb = esp_camera_fb_get();
        if (!fb) { res = ESP_FAIL; break; }

        if (!new_frame_ready && xSemaphoreTake(frame_mutex, 0) == pdTRUE) {
            memcpy(gray_buf, fb->buf, 96 * 96);
            new_frame_ready = true;
            xSemaphoreGive(frame_mutex);
        }

        bool converted = frame2jpg(fb, 60, &jpg_buf, &jpg_len);
        esp_camera_fb_return(fb);

        if (converted) {
            size_t hlen = snprintf(part_buf, 64, "\r\n--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n", (uint32_t)jpg_len);
            res = httpd_resp_send_chunk(req, part_buf, hlen);
            if (res == ESP_OK) res = httpd_resp_send_chunk(req, (const char *)jpg_buf, jpg_len);
            free(jpg_buf);
            jpg_buf = NULL;
        }
        if (res != ESP_OK) break;
        vTaskDelay(pdMS_TO_TICKS(15));
    }
    return res;
}

void startCameraServer() {
    httpd_config_t config = HTTPD_DEFAULT_CONFIG();
    config.server_port = 80;
    httpd_uri_t index_uri = { .uri = "/", .method = HTTP_GET, .handler = index_handler, .user_ctx = NULL };
    httpd_uri_t status_uri = { .uri = "/status", .method = HTTP_GET, .handler = status_handler, .user_ctx = NULL };
    httpd_handle_t server = NULL;
    if (httpd_start(&server, &config) == ESP_OK) {
        httpd_register_uri_handler(server, &index_uri);
        httpd_register_uri_handler(server, &status_uri);
    }

    httpd_config_t stream_config = HTTPD_DEFAULT_CONFIG();
    stream_config.server_port = 81;
    stream_config.ctrl_port = 32769;
    stream_config.core_id = 1;
    httpd_uri_t stream_uri = { .uri = "/stream", .method = HTTP_GET, .handler = stream_handler, .user_ctx = NULL };
    httpd_handle_t stream_server = NULL;
    if (httpd_start(&stream_server, &stream_config) == ESP_OK) {
        httpd_register_uri_handler(stream_server, &stream_uri);
    }
}

void connectWiFi() {
    WiFi.disconnect(true);
    delay(200);
    WiFi.mode(WIFI_STA);
    WiFi.begin(ssid, password);
    WiFi.setSleep(false);

    int retry = 0;
    while (WiFi.status() != WL_CONNECTED) {
        delay(500);
        Serial.print(".");
        retry++;
        if (retry > 30) ESP.restart();
    }
    Serial.print("\nLink xem Camera & AI: http://");
    Serial.println(WiFi.localIP());
}

void setup() {
    Serial.begin(115200);
    delay(1500);
    frame_mutex = xSemaphoreCreateMutex();

    camera_config_t config;
    config.ledc_channel = LEDC_CHANNEL_0;
    config.ledc_timer = LEDC_TIMER_0;
    config.pin_d0 = Y2_GPIO_NUM; config.pin_d1 = Y3_GPIO_NUM; config.pin_d2 = Y4_GPIO_NUM; config.pin_d3 = Y5_GPIO_NUM;
    config.pin_d4 = Y6_GPIO_NUM; config.pin_d5 = Y7_GPIO_NUM; config.pin_d6 = Y8_GPIO_NUM; config.pin_d7 = Y9_GPIO_NUM;
    config.pin_xclk = XCLK_GPIO_NUM; config.pin_pclk = PCLK_GPIO_NUM; config.pin_vsync = VSYNC_GPIO_NUM;
    config.pin_href = HREF_GPIO_NUM; config.pin_sccb_sda = SIOD_GPIO_NUM; config.pin_sccb_scl = SIOC_GPIO_NUM;
    config.pin_pwdn = PWDN_GPIO_NUM; config.pin_reset = RESET_GPIO_NUM;
    config.xclk_freq_hz = 10000000;
    config.pixel_format = PIXFORMAT_GRAYSCALE;
    config.frame_size = FRAMESIZE_96X96;
    config.fb_location = CAMERA_FB_IN_PSRAM;
    config.fb_count = 2;
    config.grab_mode = CAMERA_GRAB_LATEST;

    if (esp_camera_init(&config) != ESP_OK) {
        Serial.println("Loi khoi tao Camera!");
        return;
    }

    connectWiFi();

    xTaskCreatePinnedToCore(ai_task, "AI_Task", 8192, NULL, 1, NULL, 0);
    startCameraServer();
}

void loop() {
    if (WiFi.status() != WL_CONNECTED) {
        connectWiFi();
    } else {
        Serial.print("Link xem Camera & AI: http://");
        Serial.println(WiFi.localIP());
    }
    vTaskDelay(pdMS_TO_TICKS(3000));
}