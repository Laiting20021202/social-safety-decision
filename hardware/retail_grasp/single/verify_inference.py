"""Run live Temporal perception without opening any actuator command publisher."""

import argparse
import json
import signal
import time
from collections import deque
from pathlib import Path

from inference import stop
from live_view import OnlineMap
from map_viewer import watch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('--seconds', type=float, default=30, help='0 keeps the read-only stream running')
    args = parser.parse_args()
    def shutdown(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, shutdown)
    if args.seconds < 0:
        parser.error('--seconds must be nonnegative')
    frames, history = [None] * 3, deque(maxlen=32)
    relay = watch(frames, history)
    online = OnlineMap(args.capture, frames, history)
    started, stamp, count = time.monotonic(), 0, 0
    deadline = started + 150
    try:
        while True:
            if relay.poll() is not None:
                raise RuntimeError('Live NUC image relay exited')
            relay.stdin.write(b'.\n')
            relay.stdin.flush()
            current = online.fresh()
            if current is not None and current[1] > stamp:
                arrival, stamp, result, cost = current
                count += 1
                deadline = time.monotonic() + 5
                receipt = json.loads((args.capture / 'inference-ready.json').read_text())
                print(json.dumps(dict(receipt, count=count,
                                     surface=len(result['surface'][0]),
                                     fixtures=len(result['fixtures'][0]),
                                     pouches=len(result['pouches'][0]),
                                     matched_joints=result['matched_joints'],
                                     motion_authority=False)), flush=True)
            if time.monotonic() >= deadline:
                raise RuntimeError('No fresh live Temporal output: ' + online.status)
            if count and args.seconds and time.monotonic() - started >= args.seconds:
                return
            time.sleep(.15)
    finally:
        online.close()
        stop(relay)


if __name__ == '__main__':
    main()
