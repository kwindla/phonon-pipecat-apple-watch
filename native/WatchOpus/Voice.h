#pragma once
#include <stddef.h>
#include "../../.build/opus/opus-1.6.1/include/opus.h"

// Swift cannot call variadic opus_encoder_ctl directly.
static inline OpusEncoder *voice_create(void) {
    int status, delay;
    OpusEncoder *e = opus_encoder_create(16000, 1, OPUS_APPLICATION_VOIP, &status);
    if (!e) return NULL;
    if (status != OPUS_OK ||
        opus_encoder_ctl(e, OPUS_SET_BITRATE(16000)) != OPUS_OK ||
        opus_encoder_ctl(e, OPUS_SET_VBR(0)) != OPUS_OK ||
        opus_encoder_ctl(e, OPUS_SET_DTX(0)) != OPUS_OK ||
        opus_encoder_ctl(e, OPUS_SET_INBAND_FEC(0)) != OPUS_OK ||
        opus_encoder_ctl(e, OPUS_SET_PACKET_LOSS_PERC(0)) != OPUS_OK ||
        opus_encoder_ctl(e, OPUS_SET_COMPLEXITY(5)) != OPUS_OK ||
        opus_encoder_ctl(e, OPUS_GET_LOOKAHEAD(&delay)) != OPUS_OK || delay != 104) {
        opus_encoder_destroy(e);
        return NULL;
    }
    return e;
}
