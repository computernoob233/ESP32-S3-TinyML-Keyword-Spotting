"""Incremental decoder for G15 raw PCM frames (not serial log text)."""
import struct
import zlib
from dataclasses import dataclass

HEADER = struct.Struct('<4sBBBBIIHHI')
MAGIC = b'G15A'
RATE = 16000
MAX_SAMPLES = 320


@dataclass
class Frame:
    sequence: int
    sample_index: int
    pcm: bytes
    telemetry: tuple = ()


class Decoder:
    def __init__(self):
        self.buffer = bytearray()
        self.bad_frames = 0
        self.discarded_bytes = 0

    def feed(self, data):
        self.buffer.extend(data)
        frames = []
        while True:
            start = self.buffer.find(MAGIC)
            if start < 0:
                discard = max(0, len(self.buffer) - 3)
                self.discarded_bytes += discard
                del self.buffer[:discard]
                break
            if start:
                self.discarded_bytes += start
                del self.buffer[:start]
            if len(self.buffer) < HEADER.size:
                break
            _, version, flags, channels, bits, seq, rate, count, reserved, index = HEADER.unpack_from(self.buffer)
            if (version, reserved) not in ((1,0),(2,32)) or (flags,channels,bits,rate)!=(0,1,16,RATE) or not 1 <= count <= MAX_SAMPLES:
                self.bad_frames += 1
                del self.buffer[0]
                continue
            pcm_end = HEADER.size + count * 2
            end = pcm_end + reserved
            if len(self.buffer) < end + 4:
                break
            expected, = struct.unpack_from('<I', self.buffer, end)
            if zlib.crc32(self.buffer[:end]) != expected:
                self.bad_frames += 1
                del self.buffer[0]
                continue
            telemetry = struct.unpack_from("<IIBBBBf8h", self.buffer, pcm_end) if version==2 else ()
            frames.append(Frame(seq, index, bytes(self.buffer[HEADER.size:pcm_end]), telemetry))
            del self.buffer[:end + 4]
        return frames
