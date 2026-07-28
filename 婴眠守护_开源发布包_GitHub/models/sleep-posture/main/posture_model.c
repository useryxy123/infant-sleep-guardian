#include "posture_model.h"
#include "posture_xnor_weights.h"
#include "sleep_posture_xnor.h"
#include "weights_meta.h"

#include <math.h>
#include <stddef.h>
#include <stdlib.h>

#if defined(ESP_PLATFORM) || defined(ARDUINO_ARCH_ESP32)
#include "esp_heap_caps.h"
#endif

static float *s_xnor_input;
static int s_model_ready;

static const char *const k_class_names[POSTURE_MODEL_CLASS_COUNT] = {
    "supine",
    "lateral",
    "prone"
};

const char *posture_model_class_name(int class_idx) {
    if (class_idx < 0 || class_idx >= POSTURE_MODEL_CLASS_COUNT) {
        return "unknown";
    }
    return k_class_names[class_idx];
}

int posture_model_init(void) {
    if (s_model_ready) {
        return 1;
    }
    if (POSTURE_XNOR_WEIGHTS_SIZE != WEIGHT_BLOB_SIZE) {
        return 0;
    }

#if defined(ESP_PLATFORM) || defined(ARDUINO_ARCH_ESP32)
    s_xnor_input = (float *)heap_caps_malloc(
        MODEL_IN_CH * MODEL_IN_H * MODEL_IN_W * sizeof(float),
        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
#else
    s_xnor_input = (float *)malloc(MODEL_IN_CH * MODEL_IN_H * MODEL_IN_W * sizeof(float));
#endif
    if (s_xnor_input == NULL || !model_init(k_posture_xnor_weights)) {
        return 0;
    }
    s_model_ready = 1;
    return 1;
}

int posture_model_predict(double *features, double probabilities[POSTURE_MODEL_CLASS_COUNT]) {
    if (!posture_model_init()) {
        for (int i = 0; i < POSTURE_MODEL_CLASS_COUNT; ++i) {
            probabilities[i] = 0.0;
        }
        return -1;
    }

    const int pixel_feature_count = MODEL_IN_CH * MODEL_IN_H * MODEL_IN_W;
    for (int i = 0; i < pixel_feature_count; ++i) {
        s_xnor_input[i] = (float)features[i];
    }

    float logits[POSTURE_MODEL_CLASS_COUNT] = {0.0f, 0.0f, 0.0f};
    model_forward_preprocessed(
        (const float (*)[MODEL_IN_H][MODEL_IN_W])s_xnor_input,
        logits);

    float max_logit = logits[0];
    for (int i = 1; i < POSTURE_MODEL_CLASS_COUNT; ++i) {
        if (logits[i] > max_logit) max_logit = logits[i];
    }
    double probability_sum = 0.0;
    for (int i = 0; i < POSTURE_MODEL_CLASS_COUNT; ++i) {
        probabilities[i] = exp((double)logits[i] - (double)max_logit);
        probability_sum += probabilities[i];
    }
    if (probability_sum > 0.0 && isfinite(probability_sum)) {
        for (int i = 0; i < POSTURE_MODEL_CLASS_COUNT; ++i) {
            probabilities[i] /= probability_sum;
        }
    }

    int best = 0;
    for (int i = 1; i < POSTURE_MODEL_CLASS_COUNT; ++i) {
        if (probabilities[i] > probabilities[best]) {
            best = i;
        }
    }
    return best;
}
