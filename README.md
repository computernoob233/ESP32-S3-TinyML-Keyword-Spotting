# DSP and TinyML for Edge Keyword Spotting

EE401FZ · Group 15

The ESP32-S3 recognises **yes, no, go, stop, up, down, left** and **right** offline. It reads a 16 kHz I²S microphone, applies a 31-tap FIR low-pass filter and extracts 13 MFCCs per frame. A small network with int8 weights classifies the command. The OLED shows a word after two consecutive decisions agree.

Start with [the microphone loop](g15_firmware/main/g15_mic_lab.h), [FIR filter](g15_firmware/main/g15_fir31.h) and [recogniser](g15_firmware/main/g15_kws.h). The [training script](kws/train.py) uses separate speakers for training, validation and testing.

## Results

We kept the trained model fixed and changed the filter on the same 921 test clips. Without added noise, the FIR path classified 829 correctly (90.01%). With a 6.5 kHz tone, it classified 818 correctly, compared with 362 when filtering was switched off. At 1 kHz the difference was only nine clips.

- [Four-frequency comparison](results/frequency_accuracy.csv) · [Filter designs](results/filter_sweep.csv) · [Noise tests](results/filter_metrics.csv)
- [Board trials](results/board_trials.csv) record one spoken prompt per command. The desktop test scores isolated clips, while the board also checks energy, confidence and consecutive decisions.

## Run the experiments

From the repository root with Python 3.9–3.11, run the filter experiment on the 24 supplied synthetic clips.

```sh
python -m pip install -r requirements.txt
python midterm/src/run_experiments.py
```

To reproduce the recognition comparison with the supplied weights, download Mini Speech Commands (182 MB) and run the sweep.

```sh
python download_data.py
python kws/frequency_sweep/run_frequency_sweep.py
```

New results go to `midterm/rerun/results/` and `rerun/frequency_sweep/`. Optional retraining with `python kws/train.py` writes to `rerun/kws/`.

## Hardware

The [board configuration](g15_firmware/main/boards/bread-compact-wifi/config.h) uses GPIO 4, 5 and 6 for microphone WS, SCK and data, and GPIO 41 and 42 for OLED SDA and SCL. The build targets an ESP32-S3 with 16 MB flash and a 128 × 32 SSD1306 OLED.

In an ESP-IDF 5.4.4 terminal, run

```sh
cd g15_firmware
idf.py -DIDF_TARGET=esp32s3 build
```

The [PC viewer](pc_audio/live_audio_viewer.py) is optional. Run `python pc_audio/live_audio_viewer.py` from the repository root with Tk installed. For local WAV recognition on Windows, first build the replay library with MinGW.

```sh
g++ -std=c++17 -O2 -shared -Ig15_firmware/main kws/replay_model.cpp -o pc_audio/g15_kws_replay.dll
```

## Sources

Firmware framework, drivers and prompt sounds from [Xiaozhi ESP32](https://github.com/78/xiaozhi-esp32) ([MIT](g15_firmware/LICENSE)). The [Espressif graphics patch](g15_firmware/components/espressif2022__esp_emote_gfx/G15_PATCH.md) retains its Apache 2.0 licence.

[Mini Speech Commands](https://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip) by Pete Warden ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Eight [startup samples](kws/fixtures.json) were padded and converted to PCM8. The separate [filter test clips](midterm/audio/source/manifest.json) were generated with Microsoft Zira.
