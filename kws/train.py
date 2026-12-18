"""Train and evaluate an eight-command, speaker-disjoint embedded MLP."""

import os

os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
import hashlib, json
from pathlib import Path
import numpy as np
from scipy import signal
from scipy.fft import dct
from scipy.io import wavfile
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "g15_firmware/main"
RERUN = ROOT / "rerun/kws"
LABELS = ["yes", "no", "go", "stop", "up", "down", "left", "right"]
spec = json.loads((ROOT / "midterm/results/filter_coefficients.json").read_text())
B = next(v["b"] for v in spec if v["id"] == "fir_hamming_31")
SOS = next(v["sos"] for v in spec if v["id"] == "iir_butter_6")
hz = 700 * (
    10 ** (np.linspace(2595 * np.log10(1 + 60 / 700), 2595 * np.log10(1 + 7600 / 700), 42) / 2595)
    - 1
)
f = np.fft.rfftfreq(512, 1 / 16000)
bank = np.maximum(
    0,
    np.minimum(
        (f[:, None] - hz[:-2]) / (hz[1:-1] - hz[:-2]), (hz[2:] - f[:, None]) / (hz[2:] - hz[1:-1])
    ),
)
window = np.hamming(400)
basis = dct(np.eye(40), axis=1, norm="ortho")[:, :13]


def features(pcm):
    """Pool 72 frames into 12 groups of 13 MFCCs, in time order."""
    x = signal.lfilter([1, -0.97], [1], pcm)
    frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::160]
    pw = abs(np.fft.rfft(frames * window, n=512)) ** 2 / 512
    mel = np.log(np.maximum(pw @ bank, 1.0e-10))
    mf = mel @ basis
    # Align a 720 ms feature region to the centre of the strongest speech energy.
    energy = np.mean(frames**2, axis=1)
    weight = np.maximum(energy - energy.max() * 0.04, 0)
    center = int(np.floor(0.5 + np.dot(weight, np.arange(98)) / max(weight.sum(), 1e-20)))
    idx = np.clip(center - 36 + np.arange(72), 0, 97)
    pooled = mf[idx].reshape(12, 6, 13).mean(axis=1)
    pooled -= pooled.mean(0) * np.array([1.0] + [0.65] * 12)
    return pooled.ravel()


def split(p):
    # File names from the same speaker share one split, regardless of the word.
    speaker = p.stem.split("_nohash_")[0]
    return int(hashlib.sha256(speaker.encode()).hexdigest()[:8], 16) % 100


def array(name, a, typ="float"):
    a = np.asarray(a).ravel()
    fmt = (lambda x: f"{float(x):.9e}f") if typ == "float" else (lambda x: str(int(x)))
    vals = [fmt(x) for x in a]
    return (
        f"inline constexpr {typ} {name}[] = {{\n"
        + ",\n".join(",".join(vals[i : i + 12]) for i in range(0, len(vals), 12))
        + "\n};\n"
    )


def main():
    RERUN.mkdir(parents=True, exist_ok=True)
    paths = sorted((ROOT / "data/mini_speech_commands").glob("*/*.wav"))
    if len(paths) != 8000:
        raise RuntimeError("Expected 8000 WAVs. Run python download_data.py first.")
    rng = np.random.default_rng(40115)
    calibration = json.loads((ROOT / "kws/room_calibration.json").read_text())
    response = np.clip(calibration["response_db"], -12, 12)
    ambience = np.sqrt(np.maximum(calibration["noise_psd"], 1e-16))
    ambiance_ir = signal.firwin2(129, np.linspace(0, 1, 257), ambience / ambience.max())

    def room_view(w, n):
        # EQ from measured spectra, three delayed copies and shaped background noise.
        gain = rng.uniform(0.35, 1.05) if n == 1 else rng.uniform(0, 0.7)
        eq = response * gain + np.interp(
            np.linspace(0, 1, 257), np.linspace(0, 1, 8), rng.uniform(-5, 5, 8)
        )
        ir = signal.firwin2(129, np.linspace(0, 1, 257), 10 ** (eq / 20))
        y = signal.lfilter(ir, [1], w)
        dry = y.copy()
        for _ in range(3):
            delay = rng.integers(80, 1100)
            y[delay:] += dry[:-delay] * rng.uniform(-0.34, 0.34)
        level = 10 ** rng.uniform(-2.35, -1.25)
        y *= level / max(np.sqrt(np.mean(y * y)), 1e-6)
        noise = signal.lfilter(ambiance_ir, [1], rng.normal(size=len(y)))
        noise /= max(1e-9, np.sqrt(np.mean(noise * noise)))
        return y + noise * 10 ** rng.uniform(-3, -2.40)

    X = []
    Y = []
    val = []
    test = []
    variants = {}
    print("Extracting features from 8000 clips, including training variants...", flush=True)
    for p in paths:
        rate, w = wavfile.read(p)
        assert rate == 16000 and w.ndim == 1
        w = np.pad(w.astype(float)[:16000] / 32768, (0, max(0, 16000 - len(w))))
        label = LABELS.index(p.parent.name)
        group = split(p)
        if group < 80:
            for x in (
                w,
                w * rng.uniform(0.08, 0.6) + rng.normal(0, rng.uniform(0.0003, 0.004), len(w)),
                room_view(w, 1),
                room_view(w, 2),
            ):
                X.append(features(signal.lfilter(B, [1], x)))
                Y.append(label)
        elif group < 90:
            val.append((features(signal.lfilter(B, [1], w)), label))
        else:
            test.append((features(signal.lfilter(B, [1], w)), label))
            # Test the same trained model under matched inputs and controlled noise.
            noisy = w + 0.1 * np.sin(2 * np.pi * 6500 * np.arange(len(w)) / 16000)
            for name, x in [
                ("raw_clean", w),
                ("raw_tone", noisy),
                ("fir_tone", signal.lfilter(B, [1], noisy)),
                ("iir_tone", signal.sosfilt(SOS, noisy)),
            ]:
                variants.setdefault(name, []).append(features(x))
    x = np.array(X)
    mu = x.mean(0)
    sd = np.maximum(x.std(0), 1e-3)

    def norm(x):
        return np.clip((x - mu) / sd, -4, 4)

    model = MLPClassifier(
        hidden_layer_sizes=(96,), batch_size=128, max_iter=100, random_state=40115, alpha=0.03
    )
    vx, vy = map(np.array, zip(*val))
    tx, ty = map(np.array, zip(*test))
    x = norm(x)
    best = -1
    y = np.array(Y)
    with threadpool_limits(limits=1):
        for epoch in range(85):
            model.partial_fit(x, y, classes=np.arange(8))
            score = model.score(norm(vx), vy)
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}: validation accuracy {score:.2%}", flush=True)
            if score > best:
                best = score
                weights = [a.copy() for a in model.coefs_]
                bias = [a.copy() for a in model.intercepts_]
    # Each weight matrix uses its own scale. The firmware reads transposed weights.
    s1, s2 = [abs(m).max() / 127 for m in weights]
    w1, w2 = [np.rint(m / s).astype(np.int8) for m, s in zip(weights, (s1, s2))]
    s0 = 4 / 127
    sh = np.percentile(np.maximum(0, x @ weights[0] + bias[0]), 99.98) / 127

    def predict(raw):
        a = np.rint(norm(raw) / s0).astype(np.int32)
        h = np.clip(np.rint((a @ w1.astype(np.int32) * (s0 * s1) + bias[0]) / sh), 0, 127).astype(
            np.int32
        )
        return np.argmax(h @ w2.astype(np.int32) * (sh * s2) + bias[1], axis=1)

    fp = np.argmax(np.maximum(0, norm(tx) @ weights[0] + bias[0]) @ weights[1] + bias[1], axis=1)
    pred = predict(tx)
    h = "#pragma once\n#include <cstdint>\nnamespace g15kws {\n"
    for name, m, typ in [
        ("mu", mu, "float"),
        ("inv_sd", 1 / sd, "float"),
        ("w1", w1.T, "int8_t"),
        ("w2", w2.T, "int8_t"),
        ("bias1", bias[0], "float"),
        ("bias2", bias[1], "float"),
        ("scales", [s0, s0 * s1, sh, sh * s2], "float"),
    ]:
        h += array(name, m, typ)
    (RERUN / "g15_kws_weights.h").write_text(h + "}\n")
    stats = dict(
        labels=LABELS,
        training_clips=len(x) // 4,
        validation_clips=len(val),
        test_clips=len(test),
        speaker_partition="sha256(speaker) mod 100: 0-79 training, 80-89 validation, 90-99 test",
        validation_accuracy=best,
        float_accuracy=float(np.mean(fp == ty)),
        int8_accuracy=float(np.mean(pred == ty)),
        confusion=confusion_matrix(ty, pred).tolist(),
        weight_bytes=w1.size + w2.size,
        filter_comparison={
            n: float(np.mean(predict(np.array(v)) == ty)) for n, v in variants.items()
        },
    )
    (RERUN / "results.json").write_text(json.dumps(stats, indent=2))
    print(stats, flush=True)


if __name__ == "__main__":
    main()
