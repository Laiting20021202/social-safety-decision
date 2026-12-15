"""Receive DaMiao feedback from can-utils candump with kernel receive timestamps."""
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

from route import ARM, FINGER, LEFT_FINGER

BUS = {'can0': (*ARM['right'], FINGER), 'can1': (*ARM['left'], LEFT_FINGER)}
FRAME = re.compile(rb'^\((\d+\.\d+)\) (can[012]) (01[1-8])##[0-9A-F]([0-9A-F]{16})$')


def decode(line, *, buses=BUS):
    match = FRAME.fullmatch(line.strip())
    if not match:
        return None
    stamp, bus, ident, data = match.groups()
    return decode_payload(bus.decode(), int(ident, 16), bytes.fromhex(data.decode()), float(stamp), buses=buses)


def decode_payload(bus, ident, raw, stamp, *, buses=BUS):
    if bus not in buses or not 0x11 <= ident <= 0x18 or len(raw) != 8:
        return None
    slot = ident - 0x11
    if raw[0] & 15 != slot + 1:
        return None
    # DaMiao register read/write replies share the motor's state CAN ID.
    if raw[0] == slot + 1 and raw[1] == 0 and raw[2] in (0x33, 0x55):
        return None
    q = int.from_bytes(raw[1:3], 'big') * 25. / 65535 - 12.5
    if slot == 7:
        q *= .044 / -1.0472
    # Only slot 8 is the DM4310 gripper with the ±10 Nm MIT encoding.
    torque = (((raw[4] & 15) << 8 | raw[5]) * 20. / 4095 - 10.) if slot == 7 else None
    return buses[bus][slot], (stamp, q, raw[0] >> 4, torque)


def checked(samples, now, enabled=None):
    for names in BUS.values():
        for name in names:
            if name not in samples or not -.03 <= now - samples[name][0] <= .25:
                raise RuntimeError('missing current CAN reply for ' + name)
            status = samples[name][2]
            if status not in (0, 1) or (enabled is not None and status != int(enabled)):
                raise RuntimeError(f'{name}: drive state 0x{status:X}, expected {enabled}')
    return samples


class Wire:
    def __init__(self, *, buses=BUS):
        self.buses = buses
        binary = shutil.which('candump') or str(Path(__file__).with_name('candump'))
        self.process = subprocess.Popen(['stdbuf', '-oL', binary, '-L', *(f'{b},010:7F0' for b in buses)],
                                        stdout=subprocess.PIPE)
        self.lock = threading.Lock()
        self.samples = {}
        self.thread = threading.Thread(target=self.collect, daemon=True)
        self.thread.start()

    def collect(self):
        for line in self.process.stdout:
            reading = decode(line, buses=self.buses)
            if reading:
                with self.lock:
                    name, state = reading
                    self.samples[name] = state

    def current(self, enabled=None):
        if self.process.poll() is not None:
            raise RuntimeError('candump receive stream stopped')
        with self.lock:
            return checked(self.samples.copy(), time.time(), enabled)

    def wait_initial(self, *, enabled):
        """Wait only for the first complete capture before creating ROS publishers."""
        deadline = time.monotonic() + .25
        expected = {name for names in self.buses.values() for name in names}
        while self.process.poll() is None and time.monotonic() < deadline:
            with self.lock:
                if expected.issubset(self.samples) or any(s[2] != int(enabled) for s in self.samples.values()):
                    return checked(self.samples.copy(), time.time(), enabled)
            time.sleep(.002)
        return self.current(enabled=enabled)

    def disabled_after(self, names, since):
        deadline = time.monotonic() + .7
        while time.monotonic() < deadline:
            with self.lock:
                rows = {n: self.samples[n] for n in names if n in self.samples}
            if len(rows) == len(names) and all(row[0] >= since and row[2] == 0 for row in rows.values()):
                return {n: row[1] for n, row in rows.items()}
            time.sleep(.01)
        raise RuntimeError('no fresh disable acknowledgement on ' + ', '.join(names))

    def close(self):
        self.process.terminate()
        self.process.wait(timeout=3)
        self.thread.join(timeout=1)
        self.process.stdout.close()
