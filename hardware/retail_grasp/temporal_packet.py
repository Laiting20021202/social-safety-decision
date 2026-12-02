"""One Wi-Fi display message per temporal MASt3R inference, in the surveyed base frame."""
import struct
import zlib

import numpy as np

LAYERS = ('surface', 'fixtures', 'pouches')
MAGIC = b'TMC1'
HEADER = struct.Struct('<4sQIII')
MAX_POINTS = 500_000


def encode(stamp_ns, surface, colors, fixtures, pouches):
    layers = [np.asarray(x).reshape(-1,3) for x in (surface, fixtures, pouches)]
    counts = [len(x) for x in layers]
    colors = np.asarray(colors, dtype='u1').reshape(-1,3)
    if not counts[0] or counts[0] != len(colors) or sum(counts) > MAX_POINTS:
        raise ValueError('Invalid temporal layer sizes')
    xyz = np.concatenate(layers)
    if not np.isfinite(xyz).all() or np.max(np.abs(xyz)) >= 32.767:
        raise ValueError('Temporal points outside the millimetre display range')
    raw = np.rint(xyz.T * 1000.).astype('<i2').tobytes() + colors.T.tobytes()
    return HEADER.pack(MAGIC, stamp_ns, *counts) + zlib.compress(raw, 1)


def decode(data):
    if len(data) < HEADER.size:
        raise ValueError('Incomplete temporal frame')
    magic, tick, surface, fixtures, pouches = HEADER.unpack_from(data)
    total = surface + fixtures + pouches
    if magic != MAGIC or not surface or total > MAX_POINTS:
        raise ValueError('Invalid temporal frame header')
    size = 6*total + 3*surface
    stream = zlib.decompressobj()
    raw = stream.decompress(memoryview(data)[HEADER.size:], size+1)
    if len(raw) != size or not stream.eof or stream.unused_data:
        raise ValueError('Incomplete temporal points')
    xyz = np.frombuffer(raw, '<i2', count=3*total).reshape(3,total).T.astype('<f4') * .001
    rgb = np.frombuffer(raw, 'u1', offset=6*total).reshape(3,surface).T
    return tick, np.split(xyz,[surface,surface+fixtures]), rgb


def send_latest():
    import sys
    import time
    from pathlib import Path

    last = 0
    while True:
        try:
            with Path('/dev/shm/openarm-temporal-preview').open('rb') as stream:
                data = stream.read()
            tick = HEADER.unpack_from(data)[1]
            if tick != last and -.06 <= (time.time_ns()-tick)*1e-9 <= 1.5:
                sys.stdout.buffer.write(struct.pack('!I',len(data)) + data)
                sys.stdout.buffer.flush()
                last = tick
        except FileNotFoundError:
            pass
        time.sleep(.09)


if __name__ == '__main__':
    send_latest()
