"""Desktop WAV inference using the same compiled FIR/MFCC/MLP as the board."""
import ctypes
import sys
from pathlib import Path

LABELS = ('yes', 'no', 'go', 'stop', 'up', 'down', 'left', 'right')

class ReplayModel:
    def __init__(self):
        suffix = {'win32': '.dll', 'darwin': '.dylib'}.get(sys.platform, '.so')
        library = Path(__file__).resolve().with_name('g15_kws_replay' + suffix)
        self.lib = ctypes.CDLL(str(library))
        self.lib.reset_replay.argtypes = []
        self.lib.reset_replay.restype = None
        self.lib.replay_block.argtypes = [ctypes.POINTER(ctypes.c_int16), ctypes.c_int,
                                          ctypes.POINTER(ctypes.c_int)]
        self.lib.replay_block.restype = ctypes.c_int

    def reset(self):
        self.lib.reset_replay()

    def process(self, pcm):
        samples = (ctypes.c_int16 * (len(pcm)//2)).from_buffer_copy(pcm)
        confidence = ctypes.c_int()
        index = self.lib.replay_block(samples, len(samples), ctypes.byref(confidence))
        return (LABELS[index] if 0 <= index < len(LABELS) else 'listening'), confidence.value
