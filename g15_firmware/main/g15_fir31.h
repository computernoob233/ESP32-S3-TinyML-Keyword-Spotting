#pragma once
#include <array>
#include <cstddef>

namespace g15 {
// Shared by the ESP32-S3 microphone task and the desktop replay model.
// Coefficients: midterm/results/filter_coefficients.json, fir_hamming_31.
// 16 kHz, 4750 Hz design cutoff, 31 taps. No heap allocation.
class Fir31 {
public:
    void Reset() { history_.fill(0.0f); head_ = 0; }
    float ProcessSample(float input) {
        history_[head_] = input;
        float output = 0.0f;
        std::size_t index = head_;
        for (std::size_t k = 0; k < 31; ++k) {
            output += coefficients[k] * history_[index];
            index = index == 0 ? 30 : index - 1;
        }
        head_ = (head_ + 1) % 31;
        return output;
    }
    void Process(const float* input, float* output, std::size_t count) {
        for (std::size_t i = 0; i < count; ++i)
            output[i] = ProcessSample(input[i]);
    }
private:
    const std::array<float, 31> coefficients = {{
        4.9203743743e-04f,
        1.6997596544e-03f,
        -2.2634039554e-03f,
        -1.7012209225e-03f,
        6.6764929196e-03f,
        -1.9220856103e-03f,
        -1.2390372344e-02f,
        1.3818537212e-02f,
        1.2586429101e-02f,
        -3.5438594619e-02f,
        4.7973130183e-03f,
        6.2233484081e-02f,
        -6.1302453040e-02f,
        -8.4773470514e-02f,
        3.0107348236e-01f,
        5.9282813045e-01f,
        3.0107348236e-01f,
        -8.4773470514e-02f,
        -6.1302453040e-02f,
        6.2233484081e-02f,
        4.7973130183e-03f,
        -3.5438594619e-02f,
        1.2586429101e-02f,
        1.3818537212e-02f,
        -1.2390372344e-02f,
        -1.9220856103e-03f,
        6.6764929196e-03f,
        -1.7012209225e-03f,
        -2.2634039554e-03f,
        1.6997596544e-03f,
        4.9203743743e-04f
    }};
    std::array<float, 31> history_{};
    std::size_t head_ = 0;
};
} // namespace g15
