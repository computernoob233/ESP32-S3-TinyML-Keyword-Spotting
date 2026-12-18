"""Compare three preprocessing paths on the same 921 test clips with frozen weights."""

from pathlib import Path
import os

os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "rerun" / "frequency_sweep"
os.environ.setdefault("MPLCONFIGDIR", str(OUT / ".matplotlib"))
import csv
import hashlib
import importlib.util
import json
import platform
import re
import sys
import time

import numpy as np
import scipy
from scipy import signal
from scipy.io import wavfile
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FS = 16000
AMPLITUDE = 0.1
FREQUENCIES = [1000, 3500, 5000, 6500]
FILTERS = ["bypass", "FIR", "IIR"]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_training_module():
    spec = importlib.util.spec_from_file_location("g15_train_reference", ROOT / "kws/train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_parameters():
    text = (ROOT / "g15_firmware/main/g15_kws_weights.h").read_text()
    arrays = {}
    for dtype, name, body in re.findall(
        r"inline constexpr\s+(float|int8_t)\s+(\w+)\[\]\s*=\s*\{(.*?)\};", text, re.S
    ):
        tokens = [v.strip().removesuffix("f") for v in body.split(",") if v.strip()]
        # The header declares float, so reproduce its stored float32 values.
        arrays[name] = np.asarray(tokens, dtype=np.float32 if dtype == "float" else np.int8)
    assert {k: a.size for k, a in arrays.items()} == {
        "mu": 156,
        "inv_sd": 156,
        "w1": 14976,
        "w2": 768,
        "bias1": 96,
        "bias2": 8,
        "scales": 4,
    }
    return arrays


def predict(features, params):
    """Original Python quantized argmax with exported parameter values.

    Reference DSP/normalization calculations remain float64, as in train.py.
    Integer input/hidden activations and integer dot products match its method.
    No energy gate, confidence rejection or streaming trigger is applied.
    """
    mu = params["mu"].astype(np.float64)
    inv_sd = params["inv_sd"].astype(np.float64)
    scales = params["scales"].astype(np.float64)
    b1, b2 = params["bias1"].astype(np.float64), params["bias2"].astype(np.float64)
    w1 = params["w1"].reshape(96, 156).astype(np.int32)
    w2 = params["w2"].reshape(8, 96).astype(np.int32)
    normalized = np.clip((features - mu) * inv_sd, -4, 4)
    a = np.rint(normalized / scales[0]).astype(np.int32)
    h = np.clip(np.rint((a @ w1.T * scales[1] + b1) / scales[2]), 0, 127).astype(np.int32)
    scores = h @ w2.T * scales[3] + b2
    return np.argmax(scores, axis=1)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    begin = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    train = load_training_module()
    params = read_parameters()
    labels = train.LABELS
    paths = sorted((ROOT / "data/mini_speech_commands").glob("*/*.wav"))
    if len(paths) != 8000:
        raise RuntimeError("Expected 8000 WAVs. Run python download_data.py first.")
    test_paths = [p for p in paths if train.split(p) >= 90]
    assert len(test_paths) == 921
    truth = np.array([labels.index(p.parent.name) for p in test_paths])
    manifest = [
        {
            "relative_path": p.relative_to(ROOT).as_posix(),
            "label": p.parent.name,
            "sha256": sha256(p),
        }
        for p in test_paths
    ]
    write_csv(OUT / "test_manifest.csv", manifest)
    all_predictions = {}

    # Baseline and the exact existing 6.5 kHz experiment are evaluated first.
    # This detects stale parameters or a mismatched split before new conclusions.
    def condition(frequency):
        matrices = {f: [] for f in FILTERS}
        tone = (
            np.zeros(FS)
            if frequency is None
            else AMPLITUDE * np.sin(2 * np.pi * frequency * np.arange(FS) / FS)
        )
        for index, path in enumerate(test_paths):
            rate, pcm = wavfile.read(path)
            assert rate == FS and pcm.ndim == 1
            x = np.pad(pcm.astype(float)[:FS] / 32768, (0, max(0, FS - len(pcm)))) + tone
            processed = {
                "bypass": x,
                "FIR": signal.lfilter(train.B, [1], x),
                "IIR": signal.sosfilt(train.SOS, x),
            }
            for name in FILTERS:
                matrices[name].append(train.features(processed[name]))
            if (index + 1) % 300 == 0:
                print(f"{frequency or 'clean'} Hz: {index+1}/921 clips", flush=True)
        tag = "clean" if frequency is None else str(frequency)
        for name in FILTERS:
            all_predictions[(tag, name)] = predict(np.asarray(matrices[name]), params)
        counts = {name: int(np.sum(all_predictions[(tag, name)] == truth)) for name in FILTERS}
        print(f"{tag}: {counts}", flush=True)
        return counts

    clean = condition(None)
    tone6500 = condition(6500)
    expected = {
        "clean_FIR": 829,
        "tone6500_bypass": 362,
        "tone6500_FIR": 818,
        "tone6500_IIR": 823,
    }
    observed = {"clean_FIR": clean["FIR"], **{f"tone6500_{f}": tone6500[f] for f in FILTERS}}
    baseline = {"expected": expected, "observed": observed, "pass": expected == observed}
    (OUT / "baseline_check.json").write_text(json.dumps(baseline, indent=2))
    if not baseline["pass"]:
        raise AssertionError(f"Existing results not reproduced: {baseline}")
    print("BASELINE PASS: clean FIR829; 6500Hz bypass362/FIR818/IIR823", flush=True)
    for frequency in FREQUENCIES:
        if frequency != 6500:
            condition(frequency)

    summary_rows, trial_rows = [], []
    for frequency in [None] + FREQUENCIES:
        tag = "clean" if frequency is None else str(frequency)
        for name in FILTERS:
            pred = all_predictions[(tag, name)]
            count = int(np.sum(pred == truth))
            summary_rows.append(
                {
                    "frequency_hz": "clean" if frequency is None else frequency,
                    "filter": name,
                    "correct": count,
                    "total": len(truth),
                    "accuracy": count / len(truth),
                    "accuracy_percent": count / len(truth) * 100,
                }
            )
            for index, path in enumerate(test_paths):
                trial_rows.append(
                    {
                        "source": path.relative_to(ROOT).as_posix(),
                        "true_label": labels[truth[index]],
                        "frequency_hz": "clean" if frequency is None else frequency,
                        "filter": name,
                        "prediction": labels[pred[index]],
                        "correct": int(pred[index] == truth[index]),
                    }
                )
    write_csv(OUT / "frequency_accuracy.csv", summary_rows)
    write_csv(OUT / "all_predictions.csv", trial_rows)

    filter_gain_rows = []
    for frequency in FREQUENCIES:
        for name in FILTERS:
            if name == "bypass":
                gain = 0.0
            elif name == "FIR":
                gain = 20 * np.log10(
                    abs(signal.freqz(train.B, [1], worN=[frequency], fs=FS)[1][0])
                )
            else:
                gain = 20 * np.log10(
                    abs(signal.sosfreqz(train.SOS, worN=[frequency], fs=FS)[1][0])
                )
            filter_gain_rows.append(
                {"frequency_hz": frequency, "filter": name, "theoretical_gain_db": float(gain)}
            )
    write_csv(OUT / "filter_gain_at_tones.csv", filter_gain_rows)

    sources = [
        "kws/train.py",
        "kws/results.json",
        "g15_firmware/main/g15_kws_weights.h",
        "g15_firmware/main/g15_kws.h",
        "midterm/results/filter_coefficients.json",
    ]
    results = {
        "protocol": {
            "type": "PC-only, deterministic, controlled digital interference; no acoustic playback or hardware",
            "sample_rate_hz": FS,
            "clip_samples": FS,
            "test_clips": len(truth),
            "labels": labels,
            "split": "Original train.split: first eight SHA256 hex digits of speaker ID, modulo 100 >=90",
            "model": "Frozen exported integer weights; no retraining or threshold selection",
            "tone_peak_amplitude": AMPLITUDE,
            "tone_initial_phase_radians": 0,
            "tone_frequencies_hz": FREQUENCIES,
            "tone_scaling": "Fixed peak amplitude 0.1, not a fixed SNR; no clipping or per-clip normalization",
            "filters": "Original causal zero-state train.B (31-tap Hamming) and train.SOS (Butterworth6); no delay compensation",
            "evaluation": "Eight-way argmax of quantized model with original float64 Python frontend; no rejection/temporal trigger",
            "inference_audit": [
                "Header float declarations are converted to their float32 stored values, then promoted for Python reference calculations.",
                "Header w1 and w2 are transposed relative to training matrix layout; integer dot products reconstructed accordingly.",
                "Firmware uses float32 streaming FFT/MFCC, nearbyint, an energy gate and confidence 0.75 rejection; deployment also debounces triggers.",
                "This scan uses original train.features (float64) and quantized argmax, retaining the existing offline comparison protocol.",
                "Baseline count consistency establishes reported aggregate matches; it does not establish sample-wise or bitwise firmware equivalence.",
            ],
            "limitations": [
                "One fixed-amplitude, fixed-phase tone per isolated clip; not real ambient-noise or live speech accuracy.",
                "Same 921 clips reused across paired conditions; frequencies were prespecified and model remained frozen.",
                "Model was trained with FIR preprocessing; bypass and IIR are ablations of that same model, not separately trained systems.",
            ],
        },
        "baseline_consistency": baseline,
        "results": summary_rows,
        "filter_response_at_tones": filter_gain_rows,
        "source_sha256": {s: sha256(ROOT / s) for s in sources},
        "script_sha256": sha256(Path(__file__)),
        "runtime": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
            "platform": platform.platform(),
        },
        "elapsed_seconds": time.perf_counter() - begin,
    }
    (OUT / "frequency_sweep_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, ax = plt.subplots(figsize=(6, 4.1), layout="constrained")
    positions = np.arange(len(FREQUENCIES))
    ax.axvspan(1.5, 2.5, color="#f0d8a9", alpha=0.45, zorder=0)
    colors = {"bypass": "#7b8087", "FIR": "#176b87", "IIR": "#bd5d30"}
    names = {
        "bypass": "Bypass",
        "FIR": "Hamming FIR (31 taps)",
        "IIR": "Butterworth IIR (order 6)",
    }
    for index, name in enumerate(FILTERS):
        vals = [
            next(
                r["accuracy_percent"]
                for r in summary_rows
                if r["frequency_hz"] == f and r["filter"] == name
            )
            for f in FREQUENCIES
        ]
        bars = ax.bar(
            positions + (index - 1) * 0.25,
            vals,
            width=0.23,
            color=colors[name],
            label=names[name],
            zorder=3,
        )
        ax.bar_label(bars, labels=[f"{v:.1f}" for v in vals], fontsize=8, padding=3)
    clean_pct = clean["FIR"] / len(truth) * 100
    ax.axhline(
        clean_pct,
        color="#345c45",
        linestyle="--",
        linewidth=1.1,
        label=f"Clean + FIR reference ({clean_pct:.2f}%)",
    )
    ax.set_xticks(positions, ["1.0", "3.5", "5.0", "6.5"])
    ax.set(
        xlabel="Added sinusoid frequency (kHz; discrete conditions)",
        ylabel="Eight-way classification accuracy (%)",
        ylim=(0, 107),
    )
    ax.text(
        2, 103.5, "5 kHz:\ntransition band", ha="center", va="top", fontsize=8.5, color="#6c531b"
    )
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="#dddddd", linewidth=0.6)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.025),
        ncol=2,
        fontsize=8,
        frameon=False,
        columnspacing=1.25,
        handlelength=2,
    )
    for extension in ["png", "pdf", "svg"]:
        fig.savefig(
            OUT / f"frequency_accuracy.{extension}",
            dpi=220,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)
    print(
        json.dumps(
            {
                "baseline": baseline,
                "results": summary_rows,
                "elapsed_seconds": results["elapsed_seconds"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
