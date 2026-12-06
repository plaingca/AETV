/* LPCNet and FARGAN access for the station. Opus supplies model and DSP code. */
#include <stdlib.h>

#include "lpcnet.h"
#include "fargan.h"

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

API void *station_analyzer(void)
{
    return lpcnet_encoder_create();
}

API void station_analyze(void *state, const opus_int16 *pcm, float *features)
{
    /* The generic kernels also work on systems without x86 SIMD. */
    lpcnet_compute_single_frame_features(state, pcm, features, 0);
}

API void station_free_analyzer(void *state)
{
    lpcnet_encoder_destroy(state);
}

API void *station_synthesizer(const float *initial_features)
{
    FARGANState *state = calloc(1, sizeof(*state));
    if (state) {
        const float silence[320] = {0};
        fargan_init(state);
        fargan_cont(state, silence, initial_features);
    }
    return state;
}

API void station_synthesize(void *state, const float *features, float *pcm)
{
    fargan_synthesize(state, pcm, features);
}

API void station_free_synthesizer(void *state)
{
    free(state);
}
