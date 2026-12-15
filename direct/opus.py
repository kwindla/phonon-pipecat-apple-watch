"""Decode the authenticated fixed-rate Opus stream in packet order."""

import ctypes as c
from pathlib import Path
import weakref

import numpy as np

CODEC = "opus16-cbr20-v1"
FRAME_BYTES = 40
FRAME_SAMPLES = 320


def library():
    path = Path(__file__).resolve().parents[1] / ".build/opus/macosx/libopus.dylib"
    if not path.is_file():
        raise RuntimeError("Run ./build-opus.sh before the audio tests")
    lib = c.CDLL(str(path))
    lib.opus_get_version_string.argtypes = []
    lib.opus_get_version_string.restype = c.c_char_p
    if lib.opus_get_version_string() != b"libopus 1.6.1":
        raise RuntimeError("Unexpected libopus version. Run ./build-opus.sh")
    lib.opus_decoder_create.argtypes = [c.c_int, c.c_int, c.POINTER(c.c_int)]
    lib.opus_decoder_create.restype = c.c_void_p
    lib.opus_decoder_destroy.argtypes = [c.c_void_p]
    lib.opus_decoder_destroy.restype = None
    lib.opus_packet_get_nb_frames.argtypes = [c.c_char_p, c.c_int]
    lib.opus_packet_get_nb_samples.argtypes = [c.c_char_p, c.c_int, c.c_int]
    lib.opus_packet_get_nb_channels.argtypes = [c.c_char_p]
    lib.opus_decode.argtypes = [
        c.c_void_p,
        c.c_char_p,
        c.c_int,
        c.POINTER(c.c_int16),
        c.c_int,
        c.c_int,
    ]
    for fn in (
        lib.opus_packet_get_nb_channels,
        lib.opus_packet_get_nb_frames,
        lib.opus_packet_get_nb_samples,
        lib.opus_decode,
    ):
        fn.restype = c.c_int
    return lib


class Decoder:
    def __init__(self):
        self.lib = library()
        code = c.c_int()
        self.ptr = self.lib.opus_decoder_create(16000, 1, c.byref(code))
        if not self.ptr or code.value:
            raise RuntimeError("Opus decoder init failed")
        self.close = weakref.finalize(self, self.lib.opus_decoder_destroy, self.ptr)

    def decode(self, payload):
        if not self.close.alive or not payload or len(payload) % FRAME_BYTES:
            raise ValueError("Invalid Opus payload")
        pcm = bytearray()
        buf = (c.c_int16 * FRAME_SAMPLES)()
        for start in range(0, len(payload), FRAME_BYTES):
            packet = payload[start : start + FRAME_BYTES]
            if (
                self.lib.opus_packet_get_nb_channels(packet) != 1
                or self.lib.opus_packet_get_nb_frames(packet, len(packet)) != 1
                or self.lib.opus_packet_get_nb_samples(packet, len(packet), 16000)
                != FRAME_SAMPLES
                or self.lib.opus_decode(
                    self.ptr, packet, len(packet), buf, FRAME_SAMPLES, 0
                )
                != FRAME_SAMPLES
            ):
                raise ValueError("Invalid mono Opus frame")
            pcm.extend(bytes(buf))
        return bytes(pcm)


def minimum_score(packet_ms):
    return 0.45 if packet_ms == 20 else 0.75


def tone_score(data, seed, seq):
    # Allow the decoder's first 6.5 ms of lookahead and arbitrary phase.
    x = np.frombuffer(data, dtype="<i2")[104:].astype(np.float64)
    if not x.size or np.max(np.abs(x)) < 500:
        return 0.0
    expected = 9 + (seed + 7 * seq) % 23
    # Opus may change phase between frames. Measure power in short windows,
    # summing energy across the packet instead of cancelling opposite phases.
    size = 160
    chunks = x[-(len(x) // size * size) :].reshape(-1, size)
    wave = np.exp(2j * np.pi * expected * np.arange(size) / FRAME_SAMPLES)
    return float(
        np.linalg.norm(chunks @ wave)
        * np.sqrt(2 / size)
        / max(1, np.linalg.norm(chunks))
    )
