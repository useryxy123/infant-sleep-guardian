#pragma once

#ifdef __cplusplus
extern "C" {
#endif

#define POSTURE_MODEL_FEATURE_COUNT 4098
#define POSTURE_MODEL_CLASS_COUNT 3
#define POSTURE_MODEL_BACKEND "xnor_cnn"

const char *posture_model_class_name(int class_idx);
int posture_model_init(void);
int posture_model_predict(double *features, double probabilities[POSTURE_MODEL_CLASS_COUNT]);

#ifdef __cplusplus
}
#endif
