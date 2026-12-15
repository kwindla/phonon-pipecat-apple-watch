"""Generate real, compressed Opus test packets using the local macOS library."""

import ctypes as c
import math

from .opus import library


def packets(seed, count, packet_ms=40):
    lib = library()
    lib.opus_encoder_create.argtypes = [c.c_int, c.c_int, c.c_int, c.POINTER(c.c_int)]
    lib.opus_encoder_create.restype = c.c_void_p
    lib.opus_encoder_destroy.argtypes = [c.c_void_p]
    lib.opus_encoder_destroy.restype = None
    lib.opus_encoder_ctl.argtypes = [c.c_void_p, c.c_int]
    lib.opus_encode.argtypes = [
        c.c_void_p,
        c.POINTER(c.c_int16),
        c.c_int,
        c.c_char_p,
        c.c_int,
    ]
    code = c.c_int()
    enc = lib.opus_encoder_create(16000, 1, 2048, c.byref(code))
    if not enc:
        raise RuntimeError("Opus init failed")
    try:
        for option, value in [
            (4002, 16000),
            (4006, 0),
            (4016, 0),
            (4012, 0),
            (4014, 0),
            (4010, 5),
        ]:
            if lib.opus_encoder_ctl(enc, option, c.c_int(value)) != 0:
                raise RuntimeError("Opus configuration failed")
        result = []
        for index in range(count):
            freq = 9 + (seed + 7 * index) % 23
            samples = (c.c_int16 * 320)(
                *(int(8000 * math.sin(i * freq * math.pi / 160)) for i in range(320))
            )
            wire = bytearray()
            for _ in range(packet_ms // 20):
                dst = c.create_string_buffer(40)
                if lib.opus_encode(enc, samples, 320, dst, 40) != 40:
                    raise RuntimeError("Opus encode failed")
                wire.extend(dst.raw)
            result.append(bytes(wire))
        return result
    finally:
        lib.opus_encoder_destroy(enc)
