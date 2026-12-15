#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// One exclusively owned handle per stream. No calls on the audio callback.
typedef struct PhononVAD PhononVAD;
typedef struct {
    float scores[3];
    uint32_t count, state, resets;
    double volume;
} PhononVADResult;
// False accepts raw 512-sample frames. True accepts Pipecat 1280-sample batches.
// PCM is 16 kHz signed mono. State and volume apply only in call mode.
PhononVAD *phonon_vad_create(bool call_mode);
bool phonon_vad_process(PhononVAD *stream, const int16_t *pcm, size_t count, PhononVADResult *out);
// Consecutive classified non-speech samples, excluding a partial frame.
uint32_t phonon_vad_quiet_samples(const PhononVAD *stream);
void phonon_vad_reset(PhononVAD *stream);
void phonon_vad_destroy(PhononVAD *stream);
