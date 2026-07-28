#ifndef SLEEP_POSTURE_XNOR_H
#define SLEEP_POSTURE_XNOR_H

#include <stdint.h>
#include <string.h>
#include <math.h>

#define MODEL_IN_H  32
#define MODEL_IN_W  32
#define MODEL_IN_CH 4
#define NUM_CLASSES 3

/* Main entry points */
int  model_init(const uint8_t *weight_blob);
void model_forward(const float input[4][32][32], float logits[3]);
void model_forward_preprocessed(const float input[4][32][32], float logits[3]);
int  model_predict(const float input[4][32][32]);

#endif
