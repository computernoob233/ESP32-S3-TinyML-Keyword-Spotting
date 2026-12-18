#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include "g15_fir31.h"

namespace g15 {
struct DspEnergy {
    double raw = 0.0;
    double filtered = 0.0;
    std::size_t samples = 0;
};

// Same implementation is exercised by the host test and microphone task.
// Process preserves FIR state across reads. Reset only at a discontinuity.
class DspMeter {
public:
    void Reset() { filter_.Reset(); }
    DspEnergy Process(const int16_t* pcm, std::size_t count, float* filtered = nullptr) {
        DspEnergy result;
        for (std::size_t i = 0; i < count; ++i) {
            const float input = pcm[i] / 32768.0f;
            const float output = filter_.ProcessSample(input);
            if (filtered) filtered[i] = output;
            result.raw += static_cast<double>(input) * input;
            result.filtered += static_cast<double>(output) * output;
        }
        result.samples = count;
        return result;
    }
private:
    Fir31 filter_;
};
} // namespace g15
