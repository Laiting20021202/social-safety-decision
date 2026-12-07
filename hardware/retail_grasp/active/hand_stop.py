"""NUC-side supplemental veto. No ROS, CAN, trajectory or release authority."""

import json
import os
import re
import sys
import time
from pathlib import Path

FRESH_NS = 450_000_000
SERIALS = ["319522065801", "241222061342"]


class HandStop(RuntimeError):
    pass


def state_path(run):
    if not re.fullmatch(r"/tmp/openarm-hand-rgb-[A-Za-z0-9]{8}", run):
        raise HandStop("Invalid hand-stop session")
    return Path(run) / "hand-state.json"


def validate(row, run, now):
    if not isinstance(row, dict) or row.get("run") != run:
        raise HandStop("Wrong hand-stop session")
    if row.get("veto") is not False:
        raise HandStop(f"Hand veto latched: {row.get('veto')}")
    stamps = row.get("stamps")
    if (
        row.get("serials") != SERIALS
        or not isinstance(stamps, list)
        or len(stamps) != 2
        or any(type(s) is not int for s in stamps)
        or max(stamps) - min(stamps) > 45_000_000
        or not all(0 <= now - s <= FRESH_NS for s in stamps)
    ):
        raise HandStop("Missing, skewed or stale dual RGB hand observation")
    return stamps


class Guard:
    def __init__(self, run):
        self.run = run
        self.path = state_path(run)
        self.failed = None
        self.last = [0, 0]

    def check(self):
        if self.failed:
            raise HandStop(self.failed)
        try:
            row = json.loads(self.path.read_bytes())
            stamps = validate(row, self.run, time.time_ns())
            if stamps != self.last and any(a <= b for a, b in zip(stamps, self.last)):
                raise HandStop("Reordered RGB evidence")
            self.last = stamps
        except (OSError, ValueError, HandStop) as exc:
            self.failed = f"hand_stop {time.time_ns()} {exc}"
            raise HandStop(self.failed) from exc


class GuardedPublisher:
    def __init__(self, guard, publisher):
        self.guard, self.publisher = guard, publisher

    def publish(self, message):
        self.guard.check()
        self.publisher.publish(message)


def relay(run, stream):
    path = state_path(run)
    tmp = path.with_suffix(".tmp")
    previous = None

    def write(row):
        tmp.write_text(json.dumps(row))
        tmp.replace(path)

    try:
        for line in stream:
            row = json.loads(line)
            now = time.time_ns()
            stamps = validate(row, run, now)
            if previous:
                last = validate(previous, run, now)
                if any(a <= b for a, b in zip(stamps, last)):
                    raise HandStop("Repeated hand input")
            write(row)
            Guard(run).check()
            print(now - min(stamps), flush=True)
            previous = row
    except Exception as exc:
        write({"run": run, "veto": str(exc)})
        raise
    else:
        write({"run": run, "veto": "Detector closed"})


if __name__ == "__main__":
    if sys.argv[1:] == ["relay"]:
        relay(os.getcwd(), sys.stdin)
    elif sys.argv[1:] == ["check"]:
        Guard(os.environ["OPENARM_HAND_STOP"]).check()
    else:
        raise SystemExit(2)
