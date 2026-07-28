#include "face_visibility_model.h"

#define score face_visibility_model_score_impl
#include "face_visibility_model_raw.h"
#undef score

static const char *const k_class_names[FACE_VISIBILITY_MODEL_CLASS_COUNT] = {
    "face_clear",
    "face_possibly_blocked",
    "face_not_visible"
};

const char *face_visibility_model_class_name(int class_idx) {
    if (class_idx < 0 || class_idx >= FACE_VISIBILITY_MODEL_CLASS_COUNT) {
        return "unknown";
    }
    return k_class_names[class_idx];
}

int face_visibility_model_predict(double *features, double probabilities[FACE_VISIBILITY_MODEL_CLASS_COUNT]) {
    face_visibility_model_score_impl(features, probabilities);

    int best = 0;
    for (int i = 1; i < FACE_VISIBILITY_MODEL_CLASS_COUNT; ++i) {
        if (probabilities[i] > probabilities[best]) {
            best = i;
        }
    }
    return best;
}
