#pragma once
#include "sdkconfig.h"

// 1: standalone offline microphone-level experiment; 0: upstream chat app.
#define G15_MIC_LEVEL_LAB 1
// Send raw PCM to the PC viewer over the existing CH343 USB serial connection.
// UART changes to 460800 baud at runtime; use the PC viewer instead of Monitor.
#define G15_STREAM_PCM 1

#if G15_MIC_LEVEL_LAB && !CONFIG_BOARD_TYPE_BREAD_COMPACT_WIFI
#error "G15 microphone lab currently supports the bread-compact-wifi board only"
#endif
