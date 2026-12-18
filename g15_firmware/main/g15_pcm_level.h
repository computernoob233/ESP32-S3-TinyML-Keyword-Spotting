#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>

struct PcmLevel {
    double rms;
    std::size_t full_scale_samples;
};

// Level of a mono PCM16 block, relative to digital full scale.
inline PcmLevel measure_pcm_level(const std::int16_t* samples, std::size_t count) {
    double sum_squares = 0.0;
    std::size_t full_scale = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const double value = samples[i] / 32768.0;
        sum_squares += value * value;
        if (samples[i] == -32768 || samples[i] == 32767) ++full_scale;
    }
    return {count ? std::sqrt(sum_squares / count) : 0.0, full_scale};
}
