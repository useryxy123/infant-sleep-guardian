#pragma once

#ifdef __cplusplus
extern "C" {
#endif

#define FACE_VISIBILITY_MODEL_FEATURE_COUNT 4098
#define FACE_VISIBILITY_MODEL_CLASS_COUNT 3

const char *face_visibility_model_class_name(int class_idx);
int face_visibility_model_predict(double *features, double probabilities[FACE_VISIBILITY_MODEL_CLASS_COUNT]);

#ifdef __cplusplus
}
#endif
