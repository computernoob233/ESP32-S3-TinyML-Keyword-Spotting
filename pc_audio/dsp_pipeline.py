"""Causal, stateful filters using the coefficients saved in the G15 experiments."""
import json
from pathlib import Path
import numpy as np
from scipy import signal

RATE = 16000
COEFFICIENTS = Path(__file__).resolve().parents[1] / 'midterm/results/filter_coefficients.json'
FILTERS = {'No filter': 'none', 'FIR Hamming - 31 taps': 'fir_hamming_31',
           'Butterworth IIR - order 6': 'iir_butter_6'}
TONE_LABEL = '6.5 kHz tone (added on PC)'


class Pipeline:
    def __init__(self, name='No filter', interference='Off'):
        available = {entry['id']: entry for entry in json.loads(COEFFICIENTS.read_text(encoding='utf-8'))}
        self.name = name
        self.interference = interference
        self.spec = available[FILTERS[name]]
        self.reset()

    def reset(self):
        self.position = 0
        if self.spec['kind'] == 'IIR':
            self.state = np.zeros((len(self.spec['sos']), 2))
        else:
            self.state = np.zeros(max(len(self.spec['a']), len(self.spec['b'])) - 1)

    def process(self, raw):
        raw = np.asarray(raw, dtype=np.float64)
        if raw.ndim != 1 or not np.all(np.isfinite(raw)):
            raise ValueError('Expected finite mono audio')
        if not len(raw):
            return raw.copy(), raw.copy()
        incoming = raw.copy()
        if self.interference == TONE_LABEL:
            # Known, controlled interference: 0.04 peak amplitude, not microphone noise.
            phase = (np.arange(len(raw)) + self.position) % RATE
            incoming += 0.04 * np.sin(2 * np.pi * 6500 * phase / RATE)
        self.position += len(raw)
        if self.spec['kind'] == 'IIR':
            output, self.state = signal.sosfilt(self.spec['sos'], incoming, zi=self.state)
        elif self.spec['kind'] == 'FIR':
            output, self.state = signal.lfilter(self.spec['b'], self.spec['a'], incoming, zi=self.state)
        else:
            output = incoming.copy()
        return incoming, output

    def response(self):
        if self.spec['kind'] == 'IIR':
            frequency, h = signal.sosfreqz(self.spec['sos'], worN=2048, fs=RATE)
        else:
            frequency, h = signal.freqz(self.spec['b'], self.spec['a'], worN=2048, fs=RATE)
        return frequency, 20 * np.log10(np.maximum(np.abs(h), 1e-7))

    def snapshot(self):
        return {'filter': self.name, 'coefficients': self.spec,
                'interference': self.interference,
                'tone_frequency_hz': 6500 if self.interference == TONE_LABEL else None,
                'tone_peak_amplitude': 0.04 if self.interference == TONE_LABEL else 0.0,
                'samples_processed': self.position, 'initial_filter_state': self.state.tolist()}


def spectrum(values):
    values = np.asarray(values, dtype=np.float64)[-4096:]
    if len(values) < 32:
        return np.array([]), np.array([])
    freq, power = signal.periodogram(values, fs=RATE, window='hann', detrend=False, scaling='density')
    return freq, 10 * np.log10(np.maximum(power, 1e-14))


def pcm16(values):
    """Export with shared full-scale gain; never independently normalize tracks."""
    scaled = np.rint(np.asarray(values) * 32768)
    clipped = int(np.count_nonzero((scaled < -32768) | (scaled > 32767)))
    return np.clip(scaled, -32768, 32767).astype('<i2').tobytes(), clipped
