#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <driver/uart.h>
#include <driver/usb_serial_jtag.h>
#include "g15_kws.h"
#include "g15_kws_fixture.h"
#include <esp_log.h>
#include <esp_ota_ops.h>
#include <esp_timer.h>
#include "board.h"
#include "audio_codec.h"
#include "display/oled_display.h"
#include "g15_pcm_level.h"
#include "g15_lab_config.h"
#include "g15_audio_packet.h"
#include "g15_dsp_meter.h"

// Single owner of the microphone. No audio service or network is started.
inline void RunG15MicLab() {
    auto& board = Board::GetInstance();
    auto* display = dynamic_cast<OledDisplay*>(board.GetDisplay());
    if (display == nullptr) {
        ESP_LOGE("G15_MIC", "OLED initialization failed");
        return;
    }
    auto* codec = board.GetAudioCodec();
    if (codec->input_sample_rate() != 16000 || codec->input_channels() != 1) {
        ESP_LOGE("G15_MIC", "Expected 16000 Hz mono input");
        return;
    }
    static g15kws::Recognizer recognizer;
    uint8_t fixture_mask = 0;
    for (int word=0; word<8; ++word) {
        recognizer.Reset();
        g15::Fir31 fir;
        for (int i=0; i<16000; ++i) {
            if (recognizer.Push(fir.ProcessSample(g15kws::fixture[word*16000+i]/128.f))) {
                if (recognizer.Predict().label == word) fixture_mask |= (1u<<word);
            }
        }
        vTaskDelay(1);
    }
    recognizer.Reset();
    codec->Start();
    codec->EnableOutput(false);
    ESP_LOGI("G15_MIC", "Offline mic lab: PCM16, 16000 Hz, 320 samples/read");
    ESP_LOGI("G15_MIC", "RMS is digital amplitude, not calibrated sound pressure");

#if G15_STREAM_PCM
    static_assert(CONFIG_ESP_CONSOLE_UART_NUM == 0, "G15 stream expects UART0 console");
    // Keep the existing console GPIO routing and use the CH343 USB connection.
    fflush(stdout);
    if (!uart_is_driver_installed(UART_NUM_0)) {
        ESP_ERROR_CHECK(uart_driver_install(UART_NUM_0, 256, 8192, 0, nullptr, 0));
    }
    ESP_ERROR_CHECK(uart_wait_tx_done(UART_NUM_0, pdMS_TO_TICKS(1000)));
    ESP_LOGI("G15_MIC", "Switching to binary PCM at 460800 baud");
    fflush(stdout);
    ESP_ERROR_CHECK(uart_wait_tx_done(UART_NUM_0, pdMS_TO_TICKS(1000)));
    ESP_ERROR_CHECK(uart_set_baudrate(UART_NUM_0, 460800));
    esp_log_level_set("*", ESP_LOG_NONE);
    usb_serial_jtag_driver_config_t usb_cfg = {8192, 256};
    if (!usb_serial_jtag_is_driver_installed()) ESP_ERROR_CHECK(usb_serial_jtag_driver_install(&usb_cfg));
    std::array<uint8_t, g15::kMaxPacketBytes+32> packet{};
    uint32_t sequence = 0;
    uint32_t sample_index = 0;
#endif

    std::array<int16_t, 320> pcm{};
    g15::DspMeter dsp;
    double energy = 0.0;
    double filtered_energy = 0.0;
    int64_t dsp_total_us = 0;
    int64_t dsp_max_us = 0;
    unsigned dsp_blocks = 0;
    size_t window_samples = 0;
    uint32_t read_errors = 0;
    bool validated = false;
    static float filtered[320];
    int previous_word=-1, shown_word=-1, hold_samples=0, confidence=0;
    while (true) {
        const int count = codec->ReadInputSamples(pcm.data(), pcm.size());
        if (count <= 0 || count > static_cast<int>(pcm.size())) {
            ++read_errors;
            dsp.Reset(); recognizer.Reset(); previous_word=shown_word=-1; hold_samples=0;
            energy = filtered_energy = 0.0;
            window_samples = 0;
            dsp_total_us = dsp_max_us = 0;
            dsp_blocks = 0;
            if (read_errors == 1 || read_errors % 50 == 0) {
                ESP_LOGW("G15_MIC", "Microphone read failed; no new level available");
            }
            vTaskDelay(pdMS_TO_TICKS(20));
            continue;
        }
        if (!validated) {
            // The new image has initialized the screen and read microphone data.
            const auto result = esp_ota_mark_app_valid_cancel_rollback();
            ESP_LOGI("G15_MIC", "Application validation: %s", esp_err_to_name(result));
            validated = true;
        }
        const int64_t dsp_start_us = esp_timer_get_time();
        const auto levels = dsp.Process(pcm.data(), count, filtered);
        const int64_t dsp_us = esp_timer_get_time() - dsp_start_us;
        hold_samples = std::max(0,hold_samples-count);
        if (!hold_samples) shown_word=-1;
        for (int i=0;i<count;++i) {
            if (recognizer.Push(filtered[i])) {
                auto result=recognizer.Predict();
                if (result.label>=0 && result.label==previous_word) {
                    shown_word=result.label; hold_samples=16000;
                    confidence=int(result.probability*100+.5f);
                }
                previous_word=result.label;
            }
        }
        const auto total_us=esp_timer_get_time()-dsp_start_us;
#if G15_STREAM_PCM
        const auto original=g15::EncodePacket(packet.data(),packet.size(),pcm.data(),count,sequence++,sample_index);
        sample_index+=count;
        // V2 suffix: timings, displayed class/confidence, self-check mask, read errors,
        // block FIR RMS and eight uniformly spaced filtered PCM16 samples.
        packet[4]=2; g15::Put16(packet.data()+18,32);
        auto* extra=packet.data()+original-4;
        g15::Put32(extra,dsp_us);g15::Put32(extra+4,total_us);
        extra[8]=shown_word+1;extra[9]=shown_word>=0?confidence:0;extra[10]=fixture_mask;
        extra[11]=static_cast<uint8_t>(read_errors);
        float block_rms=std::sqrt(levels.filtered/count);
        std::memcpy(extra+12,&block_rms,4);
        for(int k=0;k<8;++k){
            float v=std::clamp(filtered[k*count/8]*32768.f,-32768.f,32767.f);
            g15::Put16(extra+16+2*k,static_cast<int16_t>(std::lrint(v)));
        }
        const auto bytes=original+32;
        g15::Put32(packet.data()+bytes-4,g15::Crc32(packet.data(),bytes-4));
        uart_write_bytes(UART_NUM_0,packet.data(),bytes);
        if (usb_serial_jtag_is_connected()) usb_serial_jtag_write_bytes(packet.data(),bytes,0);
#endif
        dsp_total_us += dsp_us;
        if (dsp_us > dsp_max_us) dsp_max_us = dsp_us;
        ++dsp_blocks;
        energy += levels.raw;
        filtered_energy += levels.filtered;
        window_samples += count;
        // Roughly 100 ms of audio per update, weighted by actual sample count.
        if (window_samples >= 1600) {
            const double rms = std::sqrt(energy / window_samples);
            const double filtered_rms = std::sqrt(filtered_energy / window_samples);
            display->SetG15DspLevels(rms, filtered_rms, shown_word<0?nullptr:g15kws::labels[shown_word]);
#if !G15_STREAM_PCM
            const double dbfs = rms > 1e-6 ? 20.0 * std::log10(rms) : -120.0;
            ESP_LOGI("G15_MIC", "ms=%llu samples=%u rms=%.6f dbfs=%.1f errors=%lu",
                     static_cast<unsigned long long>(esp_timer_get_time() / 1000),
                     static_cast<unsigned>(window_samples), rms, dbfs,
                     static_cast<unsigned long>(read_errors));
            ESP_LOGI("G15_DSP", "raw=%.6f fir=%.6f dsp_avg_us=%.1f dsp_max_us=%lld blocks=%u samples=%u",
                     rms, filtered_rms, static_cast<double>(dsp_total_us) / dsp_blocks,
                     static_cast<long long>(dsp_max_us), dsp_blocks,
                     static_cast<unsigned>(window_samples));
#endif
            energy = 0.0;
            filtered_energy = 0.0;
            dsp_total_us = dsp_max_us = 0;
            dsp_blocks = 0;
            window_samples = 0;
        }
    }
}
