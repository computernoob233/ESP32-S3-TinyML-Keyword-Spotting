"""Build the Hamming, FFT, sparse mel and DCT tables for the firmware."""

import train as t, numpy as np

t.RERUN.mkdir(parents=True, exist_ok=True)
a = t.array
h = "#pragma once\nnamespace g15kws {\n"
h += (
    a("window", t.window)
    + a("cosine", np.cos(2 * np.pi * np.arange(256) / 512))
    + a("sine", -np.sin(2 * np.pi * np.arange(256) / 512))
)
idx = []
g1 = []
g2 = []
for row in t.bank:
    nz = np.where(row > 0)[0]
    i = int(nz[0]) if len(nz) else 0
    idx.append(i)
    g1.append(row[i])
    g2.append(row[i + 1] if i < 39 else 0)
h += (
    a("mel_index", idx, "unsigned char")
    + a("mel1", g1)
    + a("mel2", g2)
    + a("dct_weights", t.basis.T)
)
(t.RERUN / "g15_kws_tables.h").write_text(h + "}\n")
