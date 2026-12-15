// Run on Mac with the same wrapper and pinned library as the Swift app.
#include "../native/WatchOpus/Voice.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>

int main(void) {
    OpusEncoder *encoder = voice_create();
    assert(encoder);
    int status = OPUS_OK;
    OpusDecoder *decoder = opus_decoder_create(16000, 1, &status);
    assert(decoder && status == OPUS_OK);
    uint32_t state = 97;
    for (int n = 0; n < 1000; n++) {
        opus_int16 samples[320], decoded[320];
        unsigned char encoded[40];
        for (int i = 0; i < 320; i++) {
            state = state * 1664525u + 1013904223u;
            switch (n / 250) {
                case 0: samples[i] = 0; break;
                case 1: samples[i] = i == n % 320 ? 32767 : 0; break;
                case 2: samples[i] = (state >> 31) ? 32767 : -32767; break;
                default: samples[i] = (opus_int16)(state >> 16); break;
            }
        }
        int count = opus_encode(encoder, samples, 320, encoded, sizeof(encoded));
        assert(count == 40);
        assert(opus_packet_get_nb_frames(encoded, count) == 1);
        assert(opus_packet_get_nb_channels(encoded) == 1);
        assert(opus_packet_get_nb_samples(encoded, count, 16000) == 320);
        assert(opus_decode(decoder, encoded, count, decoded, 320, 0) == 320);
    }
    opus_decoder_destroy(decoder);
    opus_encoder_destroy(encoder);
    puts("1000 mono packets, each 40 bytes and 320 samples");
}
