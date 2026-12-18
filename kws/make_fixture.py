"""Fixed held-out hardware test set. Each word uses its first held-out file by name."""

import train as t, json, numpy as np
from scipy.io import wavfile

t.RERUN.mkdir(parents=True, exist_ok=True)
fixtures = []
files = []
for word in t.LABELS:
    p = next(
        p
        for p in sorted((t.ROOT / "data/mini_speech_commands" / word).glob("*.wav"))
        if t.split(p) >= 90
    )
    rate, raw = wavfile.read(p)
    assert rate == 16000
    raw = np.pad(raw[:16000], (0, max(0, 16000 - len(raw))))
    fixtures.extend(np.clip(np.rint(raw / 256.0), -128, 127).astype(np.int8))
    files.append(p.relative_to(t.ROOT / "data").as_posix())
(t.RERUN / "g15_kws_fixture.h").write_text(
    "#pragma once\n#include <cstdint>\nnamespace g15kws {\n"
    + t.array("fixture", fixtures, "int8_t")
    + "}\n"
)
(t.RERUN / "fixtures.json").write_text(
    json.dumps(
        {
            "source": "Google Speech Commands, Pete Warden, CC BY 4.0; see README.md",
            "files": files,
            "encoding": "mono 16 kHz, padded to 1 s and converted to signed PCM8",
        },
        indent=2,
    )
)
