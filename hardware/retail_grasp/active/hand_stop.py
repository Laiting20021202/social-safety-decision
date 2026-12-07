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
    ):
        raise HandStop("Missing RGB pair or wrong camera identities")
    skew = max(stamps) - min(stamps)
    if skew > 45_000_000 or not all(0 <= now - s <= FRESH_NS for s in stamps):
        raise HandStop(
            f"Invalid current RGB pair: age_ms={(now - min(stamps)) / 1e6:.1f} skew_ms={skew / 1e6:.1f}"
        )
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
    first = 0
    streak = 0
    ready = False

    def write(row):
        tmp.write_text(json.dumps(row))
        tmp.replace(path)

    try:
        for line in stream:
            row = json.loads(line)
            now = time.time_ns()
            stamps = validate(row, run, now)
            prior_age = None
            if previous is not None:
                if any(a <= b for a, b in zip(stamps, previous)):
                    raise HandStop("Repeated hand input")
                prior_age = now - min(previous)
                if prior_age > FRESH_NS:
                    if ready:
                        raise HandStop(
                            f"Hand update gap after readiness: previous_age_ms={prior_age / 1e6:.1f}"
                        )
                    # No command state exists yet. Start over with this fresh pair.
                    streak = 0
            if not streak:
                first = stamps[0]
            streak += 1
            sam_stamp = row.get("sam_stamp", 0)
            if type(sam_stamp) is not int or not 0 <= sam_stamp <= stamps[0]:
                raise HandStop("Invalid SAM3 exposure")
            if not ready and streak >= 5 and sam_stamp >= first:
                ready = True
            if ready:
                write(row)
                Guard(run).check()
            ack = {
                "age_ms": (now - min(stamps)) / 1e6,
                "prior_age_ms": None if prior_age is None else prior_age / 1e6,
                "streak": streak,
                "ready": ready,
            }
            print(json.dumps(ack), flush=True)
            previous = stamps
    except Exception as exc:
        write({"run": run, "veto": str(exc)})
        print(json.dumps({"error": str(exc)}), flush=True)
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
