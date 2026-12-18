"""Live view and ten-second WAV capture from the G15 ESP32-S3 microphone."""
import json
import queue
import threading
import time
import wave
from collections import deque
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import numpy as np
import serial
from serial.tools import list_ports
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from audio_protocol import Decoder, RATE
from audio_protocol import Frame
from replay_model import ReplayModel
from dsp_pipeline import Pipeline, FILTERS, TONE_LABEL, spectrum, pcm16

BAUD = 460800
WINDOW = 3 * RATE
OUTPUT = Path(__file__).resolve().parent / 'recordings'


class Viewer:
    def __init__(self, root):
        self.root = root
        root.title('G15 DSP Lab - Live Microphone')
        root.geometry('1120x870')
        self.port = None
        self.worker = None
        self.stop = threading.Event()
        self.events = queue.Queue(maxsize=200)
        self.decoder = Decoder()
        self.queue_drops = 0
        self.gaps = 0
        self.frame_count = 0
        self.expected_index = None
        self.expected_sequence = None
        self.samples = deque(maxlen=WINDOW)
        self.inputs = deque(maxlen=WINDOW)
        self.outputs = deque(maxlen=WINDOW)
        self.pipeline = Pipeline()
        try:
            self.replay_model = ReplayModel()
        except OSError:
            self.replay_model = None
        self.record_inputs = []
        self.record_outputs = []
        self.record_settings = {}
        self.file_audio = None
        self.file_path = None
        self.file_position = 0
        self.file_playing = False
        self.file_due = 0.0
        self.recording = None
        self.recorded_samples = 0
        self.last_frame_time = 0.0
        self.last_draw = 0.0

        outer = ttk.Frame(root, padding=18)
        outer.pack(fill='both', expand=True)
        ttk.Label(outer, text='G15 DSP Lab', font=('Segoe UI', 20, 'bold')).pack(anchor='w')
        ttk.Label(outer, text='ESP32-S3 capture  >  PC filtering  >  Waveform and spectrum comparison').pack(anchor='w', pady=(2, 10))
        controls = ttk.Frame(outer)
        controls.pack(fill='x')
        ttk.Label(controls, text='Port').pack(side='left')
        self.port_name = tk.StringVar()
        self.port_box = ttk.Combobox(controls, textvariable=self.port_name, width=13, state='readonly')
        self.port_box.pack(side='left', padx=8)
        self.refresh_button = ttk.Button(controls, text='Refresh', command=self.refresh_ports)
        self.refresh_button.pack(side='left')
        self.connect_button = ttk.Button(controls, text='Connect', command=self.toggle_connection)
        self.connect_button.pack(side='left', padx=8)
        self.record_button = ttk.Button(controls, text='Record 10 s', command=self.start_recording, state='disabled')
        self.record_button.pack(side='left', padx=8)
        self.load_button = ttk.Button(controls, text='Load WAV', command=self.load_wav)
        self.load_button.pack(side='left', padx=4)
        self.replay_button = ttk.Button(controls, text='Replay WAV', command=self.replay, state='disabled')
        self.replay_button.pack(side='left', padx=4)
        self.export_button = ttk.Button(controls, text='Export WAVs', command=self.export_wav_comparison, state='disabled')
        self.export_button.pack(side='left', padx=4)
        ttk.Button(controls, text='Save plots', command=self.save_plots).pack(side='left', padx=4)

        dsp_controls = ttk.Frame(outer)
        dsp_controls.pack(fill='x', pady=(10, 0))
        ttk.Label(dsp_controls, text='Filter').pack(side='left')
        self.filter_name = tk.StringVar(value='No filter')
        self.filter_box = ttk.Combobox(dsp_controls, textvariable=self.filter_name,
                                     values=list(FILTERS), state='readonly', width=28)
        self.filter_box.pack(side='left', padx=8)
        self.filter_box.bind('<<ComboboxSelected>>', self.change_processing)
        ttk.Label(dsp_controls, text='Controlled interference').pack(side='left', padx=(12, 0))
        self.interference = tk.StringVar(value='Off')
        self.noise_box = ttk.Combobox(dsp_controls, textvariable=self.interference,
                                    values=['Off', TONE_LABEL], state='readonly', width=29)
        self.noise_box.pack(side='left', padx=8)
        self.noise_box.bind('<<ComboboxSelected>>', self.change_processing)

        self.status = tk.StringVar(value='Ready. Close the VS Code serial monitor before connecting.')
        ttk.Label(outer, textvariable=self.status, wraplength=950).pack(anchor='w', pady=(15, 6))
        self.level = tk.StringVar(value='RMS --     dBFS --     Peak --')
        ttk.Label(outer, textvariable=self.level, font=('Consolas', 14)).pack(anchor='w')
        self.meter = ttk.Progressbar(outer, maximum=100)
        self.meter.pack(fill='x', pady=8)

        self.figure = Figure(figsize=(10, 5), dpi=100, layout='constrained')
        self.axis, self.filtered_axis, self.spectrum_axis, self.response_axis = self.figure.subplots(2, 2).flat
        for axis in (self.axis, self.filtered_axis):
            axis.set(xlim=(-1, 0), ylim=(-0.05, 0.05), xlabel='Time relative to latest sample (s)', ylabel='Amplitude')
        self.axis.set_title('Input: microphone audio')
        self.filtered_axis.set_title('Output: No filter')
        self.line, = self.axis.plot([], [], color='#256d85', linewidth=0.7)
        self.filtered_line, = self.filtered_axis.plot([], [], color='#bf7130', linewidth=0.7)
        self.spectrum_axis.set(xlim=(0, 8000), ylim=(-140, 0), xlabel='Frequency (Hz)',
                               ylabel='PSD (dB re 1 FS²/Hz)', title='Input / output spectrum (same recent segment)')
        self.spectrum_in, = self.spectrum_axis.plot([], [], color='#256d85', label='Input', linewidth=1)
        self.spectrum_out, = self.spectrum_axis.plot([], [], color='#bf7130', label='Output', linewidth=1)
        self.spectrum_axis.legend(loc='upper right', fontsize=8)
        self.response_axis.set(xlim=(0, 8000), ylim=(-100, 5), xlabel='Frequency (Hz)',
                               ylabel='Gain (dB)', title='Selected filter: designed frequency response')
        self.response_line, = self.response_axis.plot([], [], color='#526b48')
        for axis in (self.spectrum_axis, self.response_axis):
            axis.axvspan(6000, 8000, color='#e8c9a8', alpha=0.25)
        for axis in self.figure.axes:
            axis.grid(alpha=0.2)
        self.figure.suptitle('Waveforms share one vertical scale. Shaded band: 6–8 kHz.', fontsize=10)
        self.canvas = FigureCanvasTkAgg(self.figure, master=outer)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        self.stats = tk.StringVar(value='Frames: 0    Stream gaps: 0    CRC/header errors: 0')
        ttk.Label(outer, textvariable=self.stats).pack(anchor='w', pady=(8, 3))
        self.keyword = tk.StringVar(value='Board keyword: waiting for live audio')
        ttk.Label(outer, textvariable=self.keyword).pack(anchor='w')
        self.saved = tk.StringVar(value='Recordings are saved as 16-bit WAV files in pc_audio/recordings.')
        ttk.Label(outer, textvariable=self.saved, wraplength=950).pack(anchor='w', pady=(5, 0))
        self.refresh_ports()
        self.update_filter_plot()
        root.protocol('WM_DELETE_WINDOW', self.close)
        self.tick_job = root.after(50, self.tick)

    def update_filter_plot(self):
        freq, gain = self.pipeline.response()
        self.response_line.set_data(freq, gain)
        self.filtered_axis.set_title('Output: ' + self.pipeline.name)
        self.axis.set_title('Input: microphone / WAV' if self.interference.get() == 'Off'
                            else 'Input: audio + PC-added 6.5 kHz tone')
        self.canvas.draw_idle()

    def reset_signal(self):
        self.samples.clear()
        self.inputs.clear()
        self.outputs.clear()
        self.pipeline.reset()
        self.expected_index = self.expected_sequence = None
        for line in (self.line, self.filtered_line, self.spectrum_in, self.spectrum_out):
            line.set_data([], [])

    def change_processing(self, event=None):
        if self.recording is not None:
            self.cancel_recording('Recording cancelled: DSP settings changed.')
        self.pipeline = Pipeline(self.filter_name.get(), self.interference.get())
        self.reset_signal()
        self.update_filter_plot()
        if self.file_audio is not None and self.port is None:
            self.replay()

    def load_wav(self):
        if self.port is not None:
            messagebox.showinfo('Disconnect first', 'Disconnect the live board before loading a recording.')
            return
        selected = filedialog.askopenfilename(filetypes=[('WAV audio', '*.wav')], initialdir=str(OUTPUT if OUTPUT.exists() else Path(__file__).parent))
        if not selected:
            return
        try:
            with wave.open(selected, 'rb') as audio:
                if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (RATE, 1, 2):
                    raise ValueError('Please select a 16 kHz, mono, PCM16 WAV file.')
                if not 0 < audio.getnframes() <= RATE * 300:
                    raise ValueError('Please select a recording between 0 and 300 seconds long.')
                content = audio.readframes(audio.getnframes())
        except (OSError, wave.Error, ValueError) as exc:
            messagebox.showerror('Cannot load recording', str(exc))
            return
        self.file_audio = content
        self.file_path = Path(selected).name
        self.replay_button.config(state='normal')
        self.export_button.config(state='normal')
        self.replay()

    def export_wav_comparison(self):
        if self.file_audio is None or self.port is not None:
            return
        if self.recording is not None:
            self.cancel_recording('Replacing partial capture with the complete WAV comparison.')
        offline = Pipeline(self.filter_name.get(), self.interference.get())
        self.record_settings = offline.snapshot()
        raw = np.frombuffer(self.file_audio, dtype='<i2').astype(np.float64) / 32768.0
        incoming, output = offline.process(raw)
        self.recording = bytearray(self.file_audio)
        self.record_inputs = [incoming]
        self.record_outputs = [output]
        self.recorded_samples = len(raw)
        self.save_recording()

    def replay(self):
        if self.file_audio is None or self.port is not None:
            return
        if self.recording is not None:
            self.cancel_recording('Recording cancelled: replay restarted.')
        self.reset_signal()
        self.file_position = 0
        if self.replay_model is not None:
            self.replay_model.reset()
        self.file_playing = True
        self.file_due = time.monotonic()
        self.status.set('WAV replay: ' + Path(self.file_path).name + ' (not live microphone)')

    def save_plots(self):
        if not self.inputs:
            messagebox.showinfo('No data', 'Connect the microphone or load a WAV first.')
            return
        folder = Path(__file__).resolve().parent / 'exports'
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / ('g15_dsp_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.png')
        source = ('Live microphone' if self.port is not None else 'Recorded WAV' if self.file_audio is not None else 'Disconnected microphone snapshot')
        old_title = self.figure._suptitle.get_text()
        self.figure.suptitle(f'{source} | {self.pipeline.name} | Interference: {self.interference.get()}', fontsize=10)
        try:
            self.figure.savefig(path, dpi=160)
            path.with_suffix('.json').write_text(json.dumps({'source': source, 'file': self.file_path,
                'rate_hz': RATE, 'processing': self.pipeline.snapshot(),
                'note': 'Designed filter response is theoretical; spectra are from the current audio segment.'}, indent=2), encoding='utf-8')
            self.saved.set('Saved plot: ' + path.name + ' (pc_audio/exports)')
        except OSError as exc:
            self.saved.set(f'Could not save plot: {exc}')
        finally:
            self.figure.suptitle(old_title, fontsize=10)
            self.canvas.draw_idle()

    def refresh_ports(self):
        ports = list(list_ports.comports())
        names = [p.device for p in ports]
        self.port_box['values'] = names
        if self.port_name.get() not in names:
            preferred = next((p.device for p in ports if 'CH343' in p.description.upper()), None)
            self.port_name.set(preferred or (names[0] if names else ''))

    def toggle_connection(self):
        if self.port is not None:
            self.disconnect()
            return
        if not self.port_name.get():
            messagebox.showinfo('Select a port', 'Connect the board and click Refresh.')
            return
        connection = serial.Serial()
        connection.port = self.port_name.get()
        connection.baudrate = BAUD
        connection.timeout = 0.1
        # Avoid deliberately resetting the board when opening the CH343 port.
        connection.dtr = False
        connection.rts = False
        try:
            connection.open()
        except serial.SerialException as exc:
            messagebox.showerror('Cannot open port', f'{exc}\n\nClose VS Code Monitor and other serial tools.')
            return
        self.port = connection
        self.file_playing = False
        self.file_audio = None
        self.file_path = None
        self.replay_button.config(state='disabled')
        self.export_button.config(state='disabled')
        self.load_button.config(state='disabled')
        self.decoder = Decoder()
        self.events = queue.Queue(maxsize=200)
        self.stop.clear()
        self.reset_signal()
        self.queue_drops = self.gaps = self.frame_count = 0
        self.last_frame_time = time.monotonic()
        self.connect_button.config(text='Disconnect')
        self.port_box.config(state='disabled')
        self.refresh_button.config(state='disabled')
        self.record_button.config(state='disabled')
        self.status.set('Waiting for G15 audio frames. If needed, press RESET once on the board.')
        self.worker = threading.Thread(target=self.receive, args=(connection,), daemon=True)
        self.worker.start()

    def receive(self, connection):
        try:
            while not self.stop.is_set():
                data = connection.read(min(connection.in_waiting or 1, 8192))
                for frame in self.decoder.feed(data):
                    try:
                        self.events.put_nowait(('frame', frame))
                    except queue.Full:
                        self.queue_drops += 1
        except (serial.SerialException, OSError) as exc:
            if not self.stop.is_set():
                # Make sure a disconnect notification is not hidden by a full queue.
                while True:
                    try:
                        self.events.put_nowait(('error', str(exc)))
                        break
                    except queue.Full:
                        try:
                            self.events.get_nowait()
                        except queue.Empty:
                            pass

    def disconnect(self):
        self.stop.set()
        if self.worker:
            self.worker.join(timeout=1)
        if self.port is not None:
            self.port.close()
        self.port = None
        self.worker = None
        self.events = queue.Queue(maxsize=200)
        self.connect_button.config(text='Connect')
        self.port_box.config(state='readonly')
        self.refresh_button.config(state='normal')
        self.load_button.config(state='normal')
        self.record_button.config(state='disabled')
        if self.recording is not None:
            self.cancel_recording('Recording cancelled: connection closed before 10 seconds.')
        self.keyword.set('Board keyword: disconnected')
        self.status.set('Disconnected. The last waveform is retained on screen.')

    def start_recording(self):
        if (self.port is None and not self.file_playing) or time.monotonic() - self.last_frame_time > 1:
            return
        self.recording = bytearray()
        self.record_inputs = []
        self.record_outputs = []
        self.record_settings = self.pipeline.snapshot()
        self.recorded_samples = 0
        self.record_button.config(state='disabled')
        self.saved.set('Recording 10 seconds: raw, DSP input and filtered output...')

    def cancel_recording(self, reason):
        self.recording = None
        self.record_inputs = []
        self.record_outputs = []
        self.saved.set(reason)
        self.record_button.config(state='normal' if self.port is not None else 'disabled')

    def accept_frame(self, frame):
        if frame.telemetry:
            fir_us,total_us,word,confidence,*_ = frame.telemetry
            names = ['listening','yes','no','go','stop','up','down','left','right']
            name = names[word] if word<len(names) else 'unknown'
            self.keyword.set(f'ESP32: {name}   {confidence}%   |   FIR + levels {fir_us} us   |   DSP + KWS {total_us} us')
        elif self.file_audio is not None and self.replay_model is not None:
            word, confidence = self.replay_model.process(frame.pcm)
            self.keyword.set(f'PC WAV replay (fixed FIR): {word}   {confidence}%')
        elif self.file_audio is not None:
            self.keyword.set('WAV plots only. Build the optional replay library for PC predictions.')
        else:
            self.keyword.set('Board keyword: unavailable for this source')
        pcm = np.frombuffer(frame.pcm, dtype='<i2')
        discontinuity = self.expected_index is not None and (
            frame.sample_index != self.expected_index or frame.sequence != self.expected_sequence)
        if discontinuity:
            self.gaps += 1
            # Clear rather than draw a fictitious continuous signal across missing audio.
            self.reset_signal()
            if self.recording is not None:
                self.cancel_recording('Recording cancelled: audio stream interrupted. Try again.')
        self.expected_index = (frame.sample_index + len(pcm)) & 0xffffffff
        self.expected_sequence = (frame.sequence + 1) & 0xffffffff
        raw = pcm.astype(np.float64) / 32768.0
        incoming, output = self.pipeline.process(raw)
        self.samples.extend(raw)
        self.inputs.extend(incoming)
        self.outputs.extend(output)
        self.frame_count += 1
        self.last_frame_time = time.monotonic()
        if self.recording is not None:
            remaining = RATE * 10 - self.recorded_samples
            take = min(remaining, len(pcm))
            self.recording.extend(frame.pcm[:take * 2])
            self.record_inputs.append(incoming[:take].copy())
            self.record_outputs.append(output[:take].copy())
            self.recorded_samples += take
            self.saved.set(f'Recording: {self.recorded_samples / RATE:.1f} / 10.0 s')
            if self.recorded_samples == RATE * 10:
                self.save_recording()

    def save_recording(self):
        prefix = 'g15_wav_' if self.file_audio is not None else 'g15_mic_'
        name = prefix + datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        path = OUTPUT / (name + '.wav')
        try:
            OUTPUT.mkdir(parents=True, exist_ok=True)
            input_bytes, input_clips = pcm16(np.concatenate(self.record_inputs))
            output_bytes, output_clips = pcm16(np.concatenate(self.record_outputs))
            for destination, data in ((path, self.recording),
                    (path.with_name(name + '_input.wav'), input_bytes),
                    (path.with_name(name + '_filtered.wav'), output_bytes)):
                with wave.open(str(destination), 'wb') as audio:
                    audio.setnchannels(1)
                    audio.setsampwidth(2)
                    audio.setframerate(RATE)
                    audio.writeframes(data)
            path.with_suffix('.json').write_text(json.dumps({
                'source': 'Recorded WAV replay' if self.file_audio is not None else 'ESP32-S3 I2S microphone over serial',
                'source_file': self.file_path,
                'rate_hz': RATE, 'channels': 1, 'sample_format': 'PCM16',
                'duration_seconds': len(self.recording) / (2 * RATE), 'serial_baud': BAUD,
                'processing': self.record_settings,
                'tracks': {'raw': path.name, 'input': name + '_input.wav', 'filtered': name + '_filtered.wav'},
                'pcm16_clipped_samples': {'input': input_clips, 'filtered': output_clips},
                'gain_policy': 'Shared full-scale conversion. No per-track normalization.',
                'transport_contiguous': True,
                'note': 'Sequence and sample counters check transport continuity, not hardware DMA overruns.',
            }, indent=2), encoding='utf-8')
            self.saved.set(f'Saved raw / input / filtered WAVs: {name} (pc_audio/recordings)')
        except OSError as exc:
            self.saved.set(f'Could not save recording: {exc}')
        finally:
            self.recording = None
            self.record_inputs = []
            self.record_outputs = []

    def tick(self):
        if self.file_playing and self.port is None:
            # Replay at nominal real time, with bounded work per GUI tick.
            now = time.monotonic()
            blocks = 0
            while self.file_playing and now >= self.file_due and blocks < 8:
                start = self.file_position
                data = self.file_audio[start*2:(start+320)*2]
                if not data:
                    self.file_playing = False
                    self.record_button.config(state='disabled')
                    self.status.set('WAV replay complete. Change filter to replay the same audio from the start.')
                    if self.recording is not None:
                        self.cancel_recording('Recording cancelled: fewer than 10 seconds remained in the WAV.')
                    break
                self.accept_frame(Frame(start//320, start, data))
                self.file_position += len(data)//2
                self.file_due += len(data)/(2*RATE)
                blocks += 1
        while True:
            try:
                kind, value = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == 'error':
                self.disconnect()
                self.status.set(f'Serial connection lost: {value}')
                break
            self.accept_frame(value)
        now = time.monotonic()
        if self.file_playing:
            self.record_button.config(state='disabled' if self.recording is not None else 'normal')
        if self.port is not None:
            if now - self.last_frame_time > 2:
                self.keyword.set('Board keyword: waiting for audio')
                self.status.set('No audio received. Check the streaming firmware, port and USB cable; press RESET if needed.')
                self.record_button.config(state='disabled')
                if self.recording is not None:
                    self.cancel_recording('Recording cancelled: no incoming audio.')
                    self.record_button.config(state='disabled')
            elif self.frame_count:
                self.status.set(f'Live from {self.port_name.get()} at {BAUD} baud')
                self.record_button.config(state='disabled' if self.recording is not None else 'normal')
        if self.inputs and now - self.last_draw >= 0.2:
            values = np.asarray(self.inputs)[-RATE:]
            filtered = np.asarray(self.outputs)[-RATE:]
            recent = values[-1600:]
            rms = float(np.sqrt(np.mean(recent * recent)))
            dbfs = 20 * np.log10(max(rms, 1e-6))
            peak = float(np.max(np.abs(recent)))
            output_rms = float(np.sqrt(np.mean(filtered[-1600:]**2)))
            self.level.set(f'Input RMS {rms:.5f}   Output RMS {output_rms:.5f}   Input dBFS {dbfs:.1f}')
            self.meter['value'] = max(0, min(100, (dbfs + 80) / 80 * 100))
            limit = max(0.002, float(np.max(np.abs(values))) * 1.15, float(np.max(np.abs(filtered))) * 1.15)
            self.axis.set_ylim(-limit, limit)
            self.filtered_axis.set_ylim(-limit, limit)
            self.line.set_data((np.arange(len(values)) - len(values) + 1) / RATE, values)
            self.filtered_line.set_data((np.arange(len(filtered)) - len(filtered) + 1) / RATE, filtered)
            self.spectrum_in.set_data(*spectrum(values))
            self.spectrum_out.set_data(*spectrum(filtered))
            self.canvas.draw_idle()
            self.last_draw = now
        self.stats.set(f'Frames: {self.frame_count}    Stream gaps: {self.gaps}    '
                       f'CRC/header errors: {self.decoder.bad_frames}    PC queue drops: {self.queue_drops}')
        self.tick_job = self.root.after(50, self.tick)

    def close(self):
        self.disconnect()
        self.root.after_cancel(self.tick_job)
        self.root.update_idletasks()
        self.root.destroy()


if __name__ == '__main__':
    app = tk.Tk()
    Viewer(app)
    app.mainloop()
