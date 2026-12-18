"""Causal FIR/IIR tests on the 24 synthetic input clips.

Run: python midterm/src/run_experiments.py
Data: locally generated Windows Zira synthetic speech. No external downloads.
"""
import argparse
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'rerun'
os.environ.setdefault('MPLCONFIGDIR', str(OUTPUT / '.cache' / 'matplotlib'))
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import csv
import json
import time
import sys
import numpy as np
import scipy
from scipy import signal
from scipy.io import wavfile
from scipy.fft import dct
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FS = 16000
SEED = 40115
PASS_EDGE = 3500
STOP_EDGE = 6000
SPEC_RIPPLE = 1.0
SPEC_ATTENUATION = 40.0
SCENARIOS = [('highfreq', 'High-frequency-dominated noise'),
             ('white', 'Broadband white noise'), ('hum50', '50 Hz sinusoidal interference')]
RESULTS = OUTPUT / 'results'
FIGURES = RESULTS / 'figures'
AUDIO = OUTPUT / 'audio' / 'demo'
PALETTE = ['#34495e', '#176b87', '#bd5d30', '#376f4c', '#955397', '#a47f18']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.titlesize': 12, 'figure.dpi': 140,
                     'savefig.facecolor': 'white', 'axes.grid': True, 'grid.alpha': .18})

def plain(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)

def save_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def db_power(numerator, denominator):
    return float(10 * np.log10(max(float(numerator), 1e-30) / max(float(denominator), 1e-30)))

def power(x):
    return float(np.mean(np.square(x)))

def build_filters():
    filters = [{'id': 'none', 'name': 'No filter', 'kind': 'baseline', 'b': np.array([1.]), 'a': np.array([1.]), 'taps': 1, 'order': 0}]
    for window in ['hamming', 'blackman']:
        for taps in [15, 31, 63]:
            filters.append({'id': f'fir_{window}_{taps}', 'name': f'FIR {window.title()} {taps} taps',
                            'kind': 'FIR', 'b': signal.firwin(taps, 4750, window=window, fs=FS),
                            'a': np.array([1.]), 'taps': taps, 'order': taps - 1})
    for order in [2, 4, 6, 8]:
        # Match the passband requirement at 3500 Hz. Rank stopband compliance separately.
        # buttord's critical frequency applies to its own minimum order, not every order.
        # Choose the critical frequency analytically for each actual order to give -1 dB at wp.
        warped = np.tan(np.pi * PASS_EDGE / FS)
        wc = warped / (10 ** (SPEC_RIPPLE / 10) - 1) ** (1 / (2 * order))
        critical = FS / np.pi * np.arctan(wc)
        sos = signal.butter(order, critical, fs=FS, output='sos')
        b, a = signal.sos2tf(sos)
        filters.append({'id': f'iir_butter_{order}', 'name': f'Butterworth order {order}', 'kind': 'IIR',
                        'sos': sos, 'b': b, 'a': a, 'taps': None, 'order': order})
    b, a = signal.iirnotch(50, 30, fs=FS)
    filters.append({'id': 'notch50', 'name': '50 Hz notch, Q=30', 'kind': 'notch',
                    'b': b, 'a': a, 'taps': None, 'order': 2})
    return filters

def apply_filter(filt, x, chunk_size=None):
    """One-pass causal filtering. Chunk mode preserves states across blocks."""
    if chunk_size is None:
        if 'sos' in filt:
            return signal.sosfilt(filt['sos'], x)
        return signal.lfilter(filt['b'], filt['a'], x)
    blocks = []
    if 'sos' in filt:
        state = np.zeros((len(filt['sos']), 2))
        for start in range(0, len(x), chunk_size):
            y, state = signal.sosfilt(filt['sos'], x[start:start + chunk_size], zi=state)
            blocks.append(y)
    else:
        state = np.zeros(max(len(filt['a']), len(filt['b'])) - 1)
        for start in range(0, len(x), chunk_size):
            y, state = signal.lfilter(filt['b'], filt['a'], x[start:start + chunk_size], zi=state)
            blocks.append(y)
    return np.concatenate(blocks)

def analyze_filter(filt):
    freq = np.unique(np.r_[np.linspace(0, FS / 2, 16001), PASS_EDGE, STOP_EDGE, 50.])
    if 'sos' in filt:
        _, h = signal.sosfreqz(filt['sos'], worN=freq, fs=FS)
    else:
        _, h = signal.freqz(filt['b'], filt['a'], worN=freq, fs=FS)
    db = 20 * np.log10(np.maximum(np.abs(h), 1e-15))
    pass_db = db[freq <= PASS_EDGE]
    ripple = float(np.max(pass_db) - np.min(pass_db))
    attenuation = float(-np.max(db[freq >= STOP_EDGE]))
    gd_freq = np.linspace(300, PASS_EDGE, 500)
    _, gd = signal.group_delay((filt['b'], filt['a']), w=gd_freq, fs=FS)
    delay = (filt['taps'] - 1) / (2 * FS) * 1000 if filt['kind'] in ['FIR', 'baseline'] else None
    meets = bool(ripple <= SPEC_RIPPLE + 1e-6 and attenuation >= SPEC_ATTENUATION - 1e-6)
    if filt['kind'] in ['baseline', 'notch']:
        meets = False
    return {'id': filt['id'], 'name': filt['name'], 'kind': filt['kind'], 'taps': filt['taps'],
            'order': filt['order'], 'passband_ripple_db': ripple, 'stopband_attenuation_db': attenuation,
            'delay_ms': delay, 'group_delay_min_ms': float(gd.min() / FS * 1000),
            'group_delay_max_ms': float(gd.max() / FS * 1000), 'meets_spec': meets}

def read_speech(path):
    fs, samples = wavfile.read(path)
    if fs != FS or samples.ndim != 1 or samples.dtype != np.int16:
        raise ValueError(f'Expected 16 kHz mono PCM16: {path}')
    x = samples.astype(np.float64) / 32768
    if len(x) < 400 or np.max(np.abs(x)) < 1e-6:
        raise ValueError('Invalid speech input')
    x -= x.mean()
    x *= .18 / np.sqrt(power(x))
    return x

def noise_for(kind, length, rng):
    if kind == 'hum50':
        return np.sin(2 * np.pi * 50 * np.arange(length) / FS + rng.uniform(0, 2*np.pi))
    noise = rng.standard_normal(length + FS)
    if kind == 'highfreq':
        noise = signal.sosfilt(signal.butter(8, 6000, btype='highpass', fs=FS, output='sos'), noise)
    # A warm-up second avoids the noise-generator transient in the evaluation clip.
    return noise[FS:]

def padded_components(speech, noise):
    pad = 2 * FS
    # Speech is a finite utterance, noise has a settled pre-roll and post-roll.
    speech_full = np.pad(speech, (pad, pad))
    return speech_full, noise, pad

def estimate_lag(reference, filtered):
    c = signal.correlate(filtered, reference, mode='full', method='fft')
    lags = signal.correlation_lags(len(filtered), len(reference), mode='full')
    allowed = (lags >= 0) & (lags <= 256)
    return int(lags[allowed][np.argmax(c[allowed])])

def evaluate(filt, speech, full_noise):
    full_speech, _, start = padded_components(speech, full_noise)
    ys = apply_filter(filt, full_speech)
    yn = apply_filter(filt, full_noise)
    length = len(speech)
    lag = (filt['taps'] - 1) // 2 if filt['kind'] in ['FIR', 'baseline'] else estimate_lag(full_speech, ys)
    target = slice(start + lag, start + lag + length)
    signal_out, noise_out = ys[target], yn[target]
    return {'output_snr_db': db_power(power(signal_out), power(noise_out)),
            'speech_error_snr_db': None if filt['kind']=='baseline' else db_power(power(speech), power(signal_out - speech)),
            'speech_gain_db': db_power(power(signal_out), power(speech)), 'alignment_samples': lag}, signal_out + noise_out

def mfcc_frontend(x):
    x = np.asarray(x, dtype=np.float64)
    x = np.pad(x[:FS], (0, max(0, FS - len(x))))
    emphasized = signal.lfilter([1, -.97], [1], x)
    frames = np.lib.stride_tricks.sliding_window_view(emphasized, 400)[::160].copy()
    spectrum = np.abs(np.fft.rfft(frames * np.hamming(400), n=512)) ** 2 / 512
    hz_to_mel = lambda hz: 2595*np.log10(1 + hz / 700)
    mel_points = np.linspace(hz_to_mel(60), hz_to_mel(7600), 42)
    hz_points = 700 * (10 ** (mel_points / 2595) - 1)
    frequencies = np.fft.rfftfreq(512, 1 / FS)
    bank = np.maximum(0, np.minimum((frequencies[None,:] - hz_points[:-2,None]) / (hz_points[1:-1,None] - hz_points[:-2,None]),
                                    (hz_points[2:,None] - frequencies[None,:]) / (hz_points[2:,None] - hz_points[1:-1,None])))
    logmel = np.log(np.maximum(spectrum @ bank.T, 1e-10))
    mfcc = dct(logmel, type=2, axis=1, norm='ortho')[:, :13]
    return spectrum, logmel, mfcc

def write_wav(path, x, scale):
    # A common scale for a clean/noisy/filtered comparison, not per-file peak normalization.
    y = np.asarray(x) * scale
    if np.max(np.abs(y)) > 1.0 + 1e-9:
        raise ValueError('Audio clipping')
    wavfile.write(path, FS, (np.clip(y, -1, 1) * 32767).astype(np.int16))

def save_fig(fig, name):
    fig.savefig(FIGURES / name, bbox_inches='tight', dpi=180)
    plt.close(fig)

def save_feature_figure(speech):
    _, logmel, mfcc = mfcc_frontend(speech)
    clip = np.pad(speech[:FS], (0, max(0, FS-len(speech))))
    fig,axes=plt.subplots(3,1,figsize=(9,7))
    axes[0].plot(np.arange(len(clip))/FS,clip,color='#176b87')
    axes[0].set(xlabel='Time (s)',ylabel='Amplitude',title='Synthetic "stop": 1 s crop/pad for feature demonstration')
    axes[1].imshow(logmel.T,origin='lower',aspect='auto',extent=[.0075,.9875,-.5,39.5],cmap='magma')
    axes[1].set(xlabel='Frame centre time (s)',ylabel='Mel band index',title='40 log-Mel bands, 25 ms frames, 10 ms hop')
    axes[2].imshow(mfcc.T,origin='lower',aspect='auto',extent=[.0075,.9875,-.5,12.5],cmap='coolwarm')
    axes[2].set(xlabel='Frame centre time (s)',ylabel='MFCC index',title='13 MFCCs per frame, 98 frames per 1 s crop/pad')
    fig.tight_layout();save_fig(fig,'feature_pipeline.png')

def save_notch_diagnostic(filters):
    notch=next(f for f in filters if f['id']=='notch50')
    frequencies=np.array([49.,49.5,50.,50.5,51.])
    _,h=signal.freqz(notch['b'],notch['a'],worN=frequencies,fs=FS)
    save_csv(RESULTS/'notch_detuning.csv',[
        {'frequency_hz':float(freq),'attenuation_db':float(-20*np.log10(max(abs(value),1e-15))),
         'interpretation':'ideal numerical null, not practical measured rejection' if freq==50 else 'theoretical steady-state response'}
        for freq,value in zip(frequencies,h)])

def save_noise_figure(aggregate,chosen,lookup):
    fig, axes=plt.subplots(1,3,figsize=(13,4.6))
    for ax,(sid,name) in zip(axes,SCENARIOS):
        for color,fid in zip(PALETTE,chosen):
            items=sorted([r for r in aggregate if r['filter_id']==fid and r['scenario_id']==sid],key=lambda r:r['input_snr_db'])
            ax.plot([r['input_snr_db'] for r in items],[r['output_snr_db']-r['input_snr_db'] for r in items],'-o',label=lookup[fid]['name'],color=color,markersize=4)
        ax.set(title=name.replace(' noise','\nnoise'),xlabel='Input SNR (dB)',ylabel='Component SNR improvement (dB)',xticks=[-5,0,10])
        ax.axhline(0,color='#999999',linewidth=.8)
        if sid=='hum50':
            ax.annotate('Exact 50 Hz ideal tone\nAfter 2 s noise pre-roll',(.02,.80),xycoords='axes fraction',fontsize=8)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=3,fontsize=9,frameon=False)
    fig.suptitle('24 synthetic clips, 3 noise realisations per condition (independent y-axis scales)',fontsize=12)
    fig.tight_layout(rect=(0,.15,1,.96))
    save_fig(fig,'noise_comparison.png')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'audio' / 'source',
                        help='Directory with the 24 synthetic test clips.')
    args = parser.parse_args()
    sources = sorted(args.source.glob('*.wav'))
    words = ('yes', 'no', 'go', 'stop', 'up', 'down', 'left', 'right')
    required = {f'{word}_rate{rate}.wav' for word in words for rate in (-2, 0, 2)}
    if {p.name for p in sources} != required:
        raise SystemExit(f'Expected 24 synthetic speech files in {args.source}')
    for folder in [RESULTS, FIGURES, AUDIO]:
        folder.mkdir(parents=True, exist_ok=True)
    filters = build_filters()
    metadata = [analyze_filter(f) for f in filters]
    lookup = {f['id']: f for f in filters}
    compliant_fir = [m for m in metadata if m['kind'] == 'FIR' and m['meets_spec']]
    compliant_iir = [m for m in metadata if m['kind'] == 'IIR' and m['meets_spec']]
    if not compliant_fir or not compliant_iir:
        raise AssertionError('No compliant FIR or IIR candidate')
    chosen_fir = min(compliant_fir, key=lambda m: (m['taps'], -m['stopband_attenuation_db']))['id']
    # Keep both 31-tap windows in the listening examples.
    chosen_iir = min(compliant_iir, key=lambda m: m['order'])['id']
    chosen = ['none', 'fir_hamming_31', 'fir_blackman_31', chosen_iir, 'notch50']
    chosen = list(dict.fromkeys(chosen))
    for m in metadata:
        f = lookup[m['id']]
        test_input = np.random.default_rng(SEED).standard_normal(FS)
        apply_filter(f, test_input)
        timings = []
        for _ in range(101):
            before = time.perf_counter()
            apply_filter(f, test_input)
            timings.append((time.perf_counter()-before)*1000)
        m['process_ms'] = float(np.median(timings))
    rows = []
    noise_repetitions = 3
    for index, path in enumerate(sources):
        speech = read_speech(path)
        for scenario_index, (scenario_id, _) in enumerate(SCENARIOS):
            for snr_db in [-5, 0, 10]:
                for repetition in range(noise_repetitions):
                    rng = np.random.default_rng(SEED + index*1000 + scenario_index*100 + (snr_db+5)*3 + repetition)
                    noise = noise_for(scenario_id, len(speech)+4*FS, rng)
                    eval_noise = noise[2*FS:2*FS+len(speech)]
                    noise *= np.sqrt(power(speech) / (10**(snr_db/10) * power(eval_noise)))
                    for f in filters:
                        metrics, _ = evaluate(f, speech, noise)
                        rows.append({'source': path.name, 'scenario_id': scenario_id, 'input_snr_db': snr_db,
                                     'repetition': repetition, 'filter_id': f['id'], **metrics})
        print(f'Processed {index+1}/{len(sources)} synthetic clips', flush=True)
    aggregate = []
    for f in filters:
        for scenario_id, _ in SCENARIOS:
            for snr_db in [-5, 0, 10]:
                subset = [r for r in rows if r['filter_id']==f['id'] and r['scenario_id']==scenario_id and r['input_snr_db']==snr_db]
                aggregate.append({'filter_id': f['id'], 'scenario_id': scenario_id, 'input_snr_db': snr_db,
                                  'output_snr_db': float(np.mean([r['output_snr_db'] for r in subset])),
                                  'output_snr_std_db': float(np.std([r['output_snr_db'] for r in subset], ddof=1)),
                                  'speech_error_snr_db': None if f['kind']=='baseline' else float(np.mean([r['speech_error_snr_db'] for r in subset])),
                                  'speech_gain_db': float(np.mean([r['speech_gain_db'] for r in subset])),
                                  'process_ms': next(m['process_ms'] for m in metadata if m['id']==f['id']),
                                  'n': len(subset)})
    save_csv(RESULTS/'filter_sweep.csv', metadata)
    save_csv(RESULTS/'filter_metrics.csv', aggregate)
    save_csv(RESULTS/'all_trials.csv', rows)
    # The classifier and the board use the archived Hamming design.
    coefficients = [{k: (v.tolist() if isinstance(v,np.ndarray) else v) for k,v in f.items()} for f in filters]
    (RESULTS/'filter_coefficients.json').write_text(json.dumps(coefficients, indent=2), encoding='utf-8')

    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5))
    for color, fid in zip(PALETTE, chosen[:-1]):
        f = lookup[fid]
        freq = np.linspace(0, 8000, 4097)
        _, h = signal.freqz(f['b'], f['a'], worN=freq, fs=FS)
        axes[0].plot(freq, np.maximum(20*np.log10(np.maximum(np.abs(h),1e-12)), -110), label=f['name'], color=color)
        gfreq = np.linspace(100, 3500, 500)
        _, gd = signal.group_delay((f['b'], f['a']), w=gfreq, fs=FS)
        axes[1].plot(gfreq, gd / FS * 1000, label=f['name'], color=color)
    axes[0].axvline(PASS_EDGE, color='#888888', linestyle='--', linewidth=.8)
    axes[0].axvline(STOP_EDGE, color='#888888', linestyle='--', linewidth=.8)
    axes[0].axhline(-40, color='#888888', linestyle=':', linewidth=.8)
    axes[0].set(xlabel='Frequency (Hz)', ylabel='Magnitude (dB)', xlim=(0,8000), ylim=(-100, 4), title='Causal low-pass filter responses (16 kHz sampling)')
    axes[0].legend(loc='lower left', fontsize=9)
    axes[1].set(xlabel='Frequency (Hz)', ylabel='Group delay (ms)', title='Group delay in the speech passband', xlim=(100,3500))
    fig.tight_layout()
    save_fig(fig,'filter_responses.png')

    save_noise_figure(aggregate,chosen,lookup)

    fig, ax = plt.subplots(figsize=(9,4.6))
    for kind,marker in [('FIR','o'),('IIR','s')]:
        entries=[m for m in metadata if m['kind']==kind]
        for m in entries:
            xx=m['group_delay_max_ms']
            ax.scatter(xx,m['stopband_attenuation_db'],marker=marker,s=65,facecolors=('#176b87' if m['meets_spec'] else 'white'),edgecolors='#176b87')
            ax.annotate(m['name'].replace('Butterworth ','IIR '),(xx,m['stopband_attenuation_db']),xytext=(5,3),textcoords='offset points',fontsize=8)
    ax.axhline(40,color='#bd5d30',linestyle='--',label='40 dB stopband requirement')
    ax.set(xlabel='Maximum group delay over 300-3500 Hz (ms)',ylabel='Minimum stopband attenuation (dB)',
           title='Design sweep: filled markers meet both passband and stopband requirements',xlim=(-.05,2.8))
    ax.legend(loc='lower right',fontsize=9)
    fig.tight_layout()
    save_fig(fig,'design_tradeoff.png')

    demos=[]
    speech=read_speech(args.source/'stop_rate0.wav')
    for sid,_ in SCENARIOS:
        noise=noise_for(sid,len(speech)+4*FS,np.random.default_rng(SEED+99))
        noise*=np.sqrt(power(speech)/power(noise[2*FS:2*FS+len(speech)]))
        noisy=speech+noise[2*FS:2*FS+len(speech)]
        rendered={fid:evaluate(lookup[fid],speech,noise)[1] for fid in chosen}
        scale=.90/max(np.max(np.abs(speech)),np.max(np.abs(noisy)),*(np.max(np.abs(v)) for v in rendered.values()))
        clean_path=AUDIO/f'{sid}_clean.wav'; noisy_path=AUDIO/f'{sid}_noisy.wav'
        write_wav(clean_path,speech,scale);write_wav(noisy_path,noisy,scale)
        for fid in chosen:
            out=rendered[fid]
            out_path=AUDIO/f'{sid}_{fid}.wav'
            write_wav(out_path,out,scale)
            fig,axes=plt.subplots(2,1,figsize=(9,5.5))
            t=np.arange(len(speech))/FS
            axes[0].plot(t,noisy,color='#c5cbd1',linewidth=.7,label='Noisy input')
            axes[0].plot(t,out,color='#176b87',linewidth=.8,label='Filtered output')
            axes[0].set(xlabel='Time (s)',ylabel='Amplitude',title=f'Synthetic "stop", 0 dB input SNR, {lookup[fid]["name"]}')
            axes[0].legend(fontsize=9)
            for arr,label,color in [(speech,'Clean reference','#376f4c'),(noisy,'Noisy input','#a5abb2'),(out,'Filtered output','#176b87')]:
                ff,pp=signal.welch(arr,FS,nperseg=min(512,len(arr)))
                axes[1].plot(ff,10*np.log10(np.maximum(pp,1e-15)),label=label,color=color,linewidth=1)
            axes[1].set(xlabel='Frequency (Hz)',ylabel='PSD (dB/Hz)',ylim=(-120,-20))
            axes[1].legend(fontsize=9)
            fig.tight_layout()
            image_path=f'{sid}_{fid}.png';save_fig(fig,image_path)
            demos.append({'scenario_id':sid,'filter_id':fid,'clean_audio':str(clean_path.relative_to(OUTPUT)).replace('\\','/'),
                          'noisy_audio':str(noisy_path.relative_to(OUTPUT)).replace('\\','/'),
                          'filtered_audio':str(out_path.relative_to(OUTPUT)).replace('\\','/'),
                          'figure':f'results/figures/{image_path}'})
    save_feature_figure(speech)
    save_notch_diagnostic(filters)
    summary={'meta':{'sample_rate':FS,'speech_source':'Windows Microsoft Zira Desktop text-to-speech, one synthetic voice',
                    'clip_count':len(sources),'noise_repetitions':noise_repetitions,'trial_count':len(rows),'seed':SEED,
                    'spec':{'passband_edge_hz':PASS_EDGE,'stopband_edge_hz':STOP_EDGE,'max_ripple_db':SPEC_RIPPLE,'min_attenuation_db':SPEC_ATTENUATION},
                    'snr_definition':'10 log10(mean((H*s)^2)/mean((H*n)^2)), aligned full-clip evaluation interval including silence; not recognition accuracy',
                    'alignment':'FIR exact fixed delay, IIR best single integer lag on clean reference (offline evaluation only)',
                    'noise_definition':{'highfreq':'Gaussian noise shaped by an 8th-order causal 6000 Hz high-pass filter, with a warm-up second',
                                        'white':'Broadband Gaussian white noise','hum50':'50 Hz sine with random initial phase'},
                    'versions':{'python':sys.version.split()[0],'numpy':np.__version__,'scipy':scipy.__version__}},
             'filters':metadata,'selected_filter_ids':chosen,'candidate_fir':chosen_fir,'candidate_iir':chosen_iir,
             'scenarios':[{'id':sid,'name':name} for sid,name in SCENARIOS],'aggregate':aggregate,'demo':demos}
    (RESULTS/'summary.json').write_text(json.dumps(summary,indent=2,default=plain),encoding='utf-8')
    print(json.dumps({'trials':len(rows),'candidate_fir':chosen_fir,'candidate_iir':chosen_iir,'filters':metadata},indent=2,default=plain),flush=True)

if __name__=='__main__': main()
