#pragma once
#include <cstddef>
#include <cstdint>

// Wire format shared with pc_audio/audio_protocol.py; all integers little-endian.
namespace g15 {
constexpr size_t kMaxSamples = 320;
constexpr size_t kHeaderBytes = 24;
constexpr size_t kMaxPacketBytes = kHeaderBytes + kMaxSamples * 2 + 4;

inline void Put16(uint8_t* p, uint16_t value) {
    p[0] = value & 255; p[1] = value >> 8;
}
inline void Put32(uint8_t* p, uint32_t value) {
    for (unsigned i = 0; i < 4; ++i) p[i] = (value >> (8 * i)) & 255;
}
inline uint32_t Crc32(const uint8_t* p, size_t count) {
    uint32_t crc = 0xffffffffu;
    for (size_t i = 0; i < count; ++i) {
        crc ^= p[i];
        for (unsigned bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ ((crc & 1) ? 0xedb88320u : 0u);
    }
    return crc ^ 0xffffffffu;
}
inline size_t EncodePacket(uint8_t* out, size_t capacity, const int16_t* pcm,
                           size_t count, uint32_t sequence, uint32_t sample_index) {
    const size_t bytes = kHeaderBytes + 2 * count;
    if (!out || !pcm || count == 0 || count > kMaxSamples || capacity < bytes + 4)
        return 0;
    out[0] = 'G'; out[1] = '1'; out[2] = '5'; out[3] = 'A';
    out[4] = 1; out[5] = 0; out[6] = 1; out[7] = 16;
    Put32(out + 8, sequence);
    Put32(out + 12, 16000);
    Put16(out + 16, static_cast<uint16_t>(count));
    Put16(out + 18, 0);
    Put32(out + 20, sample_index);
    for (size_t i = 0; i < count; ++i)
        Put16(out + kHeaderBytes + 2 * i, static_cast<uint16_t>(pcm[i]));
    Put32(out + bytes, Crc32(out, bytes));
    return bytes + 4;
}
}
