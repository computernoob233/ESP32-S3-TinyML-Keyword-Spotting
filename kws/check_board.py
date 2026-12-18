"""Measure actual V2 telemetry on either board port. No audio is saved."""

import argparse, json, sys, time
from pathlib import Path
import numpy as np
from scipy.signal import lfilter
import serial

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pc_audio"))
from audio_protocol import Decoder
from dsp_pipeline import COEFFICIENTS

LABELS = ["listening", "yes", "no", "go", "stop", "up", "down", "left", "right"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    coeff = next(
        v["b"] for v in json.loads(COEFFICIENTS.read_text()) if v["id"] == "fir_hamming_31"
    )
    state = np.zeros(30)
    decoder = Decoder()
    link = serial.Serial()
    link.port = args.port
    link.baudrate = 460800
    link.timeout = 0.12
    link.dtr = False
    link.rts = False
    times = []
    points = []
    rmserr = []
    matches = []
    counts = {}
    gaps = 0
    last = None
    last_seq = None
    samples = 0
    with link:
        start = time.monotonic()
        first = None
        last_rx = None
        while time.monotonic() - start < args.seconds + 10:
            for frame in decoder.feed(link.read(link.in_waiting or 1)):
                if not frame.telemetry:
                    continue
                now = time.monotonic()
                first = now if first is None else first
                last_rx = now
                gap = last is not None and (
                    frame.sample_index != last or frame.sequence != last_seq
                )
                if gap:
                    gaps += 1
                pcm = np.frombuffer(frame.pcm, "<i2")
                x = pcm.astype(float) / 32768.0
                y, state = lfilter(coeff, [1.0], x, zi=state if not gap else np.zeros(30))
                fir_us, total_us, word, prob, mask, errs, rms, *probes = frame.telemetry
                # Skip first block of each run: PC does not have the previous 30 samples.
                if last is not None and not gap:
                    rmserr.append(abs(np.sqrt(np.mean(y * y)) - rms))
                    ref = np.rint(np.clip(y[np.arange(8) * len(x) // 8] * 32768, -32768, 32767))
                    points.extend(np.abs(ref - probes).tolist())
                times.append((fir_us, total_us))
                samples += len(x)
                counts[LABELS[word]] = counts.get(LABELS[word], 0) + 1
                matches.append((mask, errs))
                last = (frame.sample_index + len(x)) & 0xFFFFFFFF
                last_seq = (frame.sequence + 1) & 0xFFFFFFFF
            if first is not None and time.monotonic() - first >= args.seconds:
                break
    if not times:
        raise RuntimeError("No V2 hardware frames")
    dt = last_rx - first
    t = np.array(times)
    stats = dict(
        stream_seconds=dt,
        frames=len(times),
        samples=samples,
        estimated_rate=(samples - 320) / max(1e-6, dt),
        sequence_gaps=gaps,
        crc_header_errors=decoder.bad_frames,
        mic_error_counter_range=[min(v[1] for v in matches), max(v[1] for v in matches)],
        fir_rms_max_abs_error=max(rmserr),
        filtered_probe_count=len(points),
        max_pcm16_probe_error=max(points),
        fir_us_mean=float(t[:, 0].mean()),
        fir_us_max=int(t[:, 0].max()),
        fir_mfcc_model_us_mean=float(t[:, 1].mean()),
        fir_mfcc_model_us_p99=float(np.percentile(t[:, 1], 99)),
        fir_mfcc_model_us_max=int(t[:, 1].max()),
        flash_fixture_correct=[LABELS[i + 1] for i in range(8) if matches[-1][0] & (1 << i)],
        displayed_status_frame_counts=counts,
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    print(json.dumps(stats, indent=2))
    args.output.write_text(json.dumps(stats, indent=2))
    if (
        gaps
        or decoder.bad_frames
        or dt < args.seconds - 0.3
        or max(points) > 1
        or max(rmserr) > 1e-6
    ):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
