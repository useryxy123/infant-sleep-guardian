#pragma once

#include <cstddef>
#include <cstdint>

extern const unsigned char g_baby_cry_model[];
extern const unsigned int g_baby_cry_model_len;
extern const unsigned char g_speech_veto_model[];
extern const unsigned int g_speech_veto_model_len;

static constexpr int kAudioSampleRateHz = 16000;
static constexpr int kAudioWindowSamples = 16000;
static constexpr int kInferenceHopMs = 500;
static constexpr int kFeatureFrames = 98;
static constexpr int kFeatureBins = 40;
static constexpr int kFeatureChannels = 1;
static constexpr int kStftFrameLength = 400;
static constexpr int kStftFrameStep = 160;
static constexpr int kFftLength = 512;
static constexpr float kMelLowerHz = 80.0f;
static constexpr float kMelUpperHz = 3800.0f;

static constexpr float kCryProbabilityThreshold = 0.84f;
static constexpr int8_t kCryQuantizedThreshold = 87;
static constexpr float kSpeechProbabilityThreshold = 0.10f;
static constexpr int8_t kSpeechQuantizedThreshold = 0;

static constexpr int kTemporalWindowCount = 4;
static constexpr int kTemporalTriggerCount = 3;
