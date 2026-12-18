#include "g15_kws.h"
#include "g15_fir31.h"
#include <cstdint>

#ifdef _WIN32
#define G15_EXPORT extern "C" __declspec(dllexport)
#else
#define G15_EXPORT extern "C" __attribute__((visibility("default")))
#endif

// A single viewer replays one WAV at a time. The live port always uses the
// prediction received from the ESP32, independently of this desktop decoder.
namespace {
g15kws::Recognizer recognizer;
g15::Fir31 filter;
int previous = -1;
int displayed = -1;
int hold = 0;
int confidence = 0;
}
G15_EXPORT void reset_replay() {
    filter.Reset();
    recognizer.Reset();
    previous = displayed = -1;
    hold = confidence = 0;
    // A one-second file usually starts after the board has already heard silence.
    for (int i = 0; i < 16000; ++i) recognizer.Push(0.f);
}
G15_EXPORT int replay_block(const int16_t* pcm, int count, int* score) {
    hold = std::max(0, hold-count);
    if (!hold) displayed = -1;
    for (int i=0; i<count; ++i) {
        if (!recognizer.Push(filter.ProcessSample(pcm[i]/32768.f))) continue;
        const auto result = recognizer.Predict();
        if (result.label >= 0 && result.label == previous) {
            displayed = result.label;
            confidence = int(result.probability * 100 + .5f);
            hold = 16000;
        }
        previous = result.label;
    }
    *score = displayed >= 0 ? confidence : 0;
    return displayed;
}
