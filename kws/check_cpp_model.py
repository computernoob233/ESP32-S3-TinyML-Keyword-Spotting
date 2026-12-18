"""Evaluate the actual embedded FIR/MFCC/quantized classifier on all held-out WAVs."""

import json, subprocess, tempfile
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from train import ROOT, DEST, LABELS, split, RERUN

RUNNER = """
#include <cstdio>
#include <cstdint>
#include "g15_fir31.h"
#include "g15_kws.h"
int main(int argc,char** argv){
    if(argc!=2)return 1;
    FILE* stream=fopen(argv[1],"rb");
    if(!stream)return 2;
    static int16_t clip[16000];
    while(fread(clip,sizeof(int16_t),16000,stream)==16000){
        g15::Fir31 fir;
        static g15kws::Recognizer recognizer;
        recognizer.Reset();
        for(auto x:clip){
            if(recognizer.Push(fir.ProcessSample(x/32768.f))){
                auto p=recognizer.Predict();
                printf("%d\\n",p.label);
            }
        }
    }
    return fclose(stream);
}
"""


def main():
    paths = [
        p for p in sorted((ROOT / "data/mini_speech_commands").glob("*/*.wav")) if split(p) >= 90
    ]
    if len(paths) != 921:
        raise RuntimeError("Use python download_data.py to prepare the test set.")
    RERUN.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        source = tmp / "check.cpp"
        exe = tmp / "check.exe"
        pcm = tmp / "speech.bin"
        source.write_text(RUNNER)
        subprocess.run(
            ["g++", "-std=c++17", "-O2", "-I", str(DEST), str(source), "-o", str(exe)], check=True
        )
        with pcm.open("wb") as out:
            for p in paths:
                fs, x = wavfile.read(p)
                assert fs == 16000
                np.pad(x[:16000], (0, max(0, 16000 - len(x)))).astype("<i2").tofile(out)
        preds = np.asarray(
            subprocess.check_output([str(exe), str(pcm)], text=True).split(), dtype=int
        )
    expected = np.array([LABELS.index(p.parent.name) for p in paths])
    assert len(preds) == len(expected) == 921
    r = dict(
        clips=len(preds),
        correct=int(sum(preds == expected)),
        rejected=int(sum(preds == -1)),
        wrong=int(sum((preds != expected) & (preds != -1))),
        criterion="one aligned one-second window per held-out clip; portable C++ including confidence and energy gate; live two-window confirmation evaluated separately",
        per_word={
            word: {
                "total": int(sum(expected == i)),
                "correct": int(sum((expected == i) & (preds == i))),
            }
            for i, word in enumerate(LABELS)
        },
    )
    (RERUN / "cpp_results.json").write_text(json.dumps(r, indent=2))
    print(r)


if __name__ == "__main__":
    main()
