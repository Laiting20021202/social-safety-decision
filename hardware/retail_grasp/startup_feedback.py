"""Read both arms' DaMiao encoders before either hardware interface activates."""
from contextlib import ExitStack
import json
import select
import socket
import struct
import sys
import time

from wire import BUS, checked, decode_payload


FRAME = struct.Struct('=IBB2x64s')
# Linux treats CAN_ERR_FLAG in a filter mask as an error subscription.
REPLY_MASK = socket.CAN_SFF_MASK | socket.CAN_EFF_FLAG | socket.CAN_RTR_FLAG


def read_encoders(channels):
    samples = {}
    deadline = time.monotonic() + .25
    for number in range(1, 9):
        # The installed openarm_can library's create_refresh_command, with CAN-FD BRS.
        refresh = FRAME.pack(0x7FF, 8, 1, bytes((number, 0, 0xCC, 0, 0, 0, 0, 0)))
        for channel in channels:
            channel.send(refresh)
    while len(samples) < 16:
        ready, _, _ = select.select(list(channels), [], [], max(0., deadline - time.monotonic()))
        if not ready or time.monotonic() > deadline:
            break
        for channel in ready:
            packet = channel.recv(FRAME.size)
            if len(packet) != FRAME.size:
                continue
            ident, length, _, data = FRAME.unpack(packet)
            reading = decode_payload(channels[channel], ident, data[:length], time.time())
            if reading:
                samples[reading[0]] = reading[1]
    return samples


def probe_encoders():
    filters = b''.join(struct.pack('=II', ident, REPLY_MASK) for ident in range(0x11, 0x19))
    with ExitStack() as stack:
        channels = {}
        for bus in BUS:
            channel = stack.enter_context(socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW))
            channel.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, filters)
            channel.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FD_FRAMES, 1)
            channel.bind((bus,))
            channel.setblocking(False)
            channels[channel] = bus
        return read_encoders(channels)


def require_supported_feedback(samples, *, enabled=False):
    missing = []
    for bus, names in BUS.items():
        ids = [f'0x{i:02X}' for i, name in enumerate(names, 0x11) if name not in samples]
        if ids:
            missing.append(f'{bus} 缺少 {", ".join(ids)}')
    if missing:
        raise RuntimeError('雙臂編碼器查詢未完成。' + '、'.join(missing) + '。請核對馬達電源、急停與 CAN 接線。')
    checked(samples, time.time(), enabled=enabled)
    for bus, names in BUS.items():
        for slot, limit in ((0, .20), (1, .20), (3, .28)):
            if abs(samples[names[slot]][1]) > limit:
                raise RuntimeError(f'{bus} {names[slot]} 偏離有支撐的垂下起點')
        finger_position = samples[names[-1]][1]
        if not -.002 <= finger_position <= .046:
            raise RuntimeError(f'{bus} {names[-1]} 實測單指位置 {finger_position * 1000:.2f} mm，'
                               '超出取放測試啟動範圍 −2.00 至 46.00 mm。')


if __name__ == '__main__':
    samples = probe_encoders()
    print(json.dumps(samples))
    try:
        require_supported_feedback(samples)
    except RuntimeError as exc:
        sys.exit(str(exc))
