"""Collect paired Isaac evidence and hashes. Never pool decisions as trials."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for data in iter(lambda: f.read(1 << 20), b""):
            h.update(data)
        return h.hexdigest()


def collect(path):
    base, name = path.parent, path.name
    (folder,) = path.glob("83911-3x-*")
    data = json.loads((folder / "summary.json").read_text())
    audit = json.loads((base / f"{name}.json").read_text())
    with (base / f"{name}.csv").open() as f:
        rows = list(csv.DictReader(f))
    if (
        audit["run"] != folder.name
        or audit["n"] != len(rows)
        or data["hand_scenario"] != name
        or data["seed"] != 83911
        or data["speed"] != 3
        or data["robot_authorized"] is not False
    ):
        raise ValueError("Run metadata mismatch")
    events = data["observations"]
    if len(events) != len(rows) or any(
        int(row["seq"]) != event["seq"]
        or int(row["tick"]) != event["tick"]
        or row["action"] != event["action"]
        for row, event in zip(rows, events)
    ):
        raise ValueError("Misaligned decision stream")
    decoder = json.JSONDecoder()
    media = (base / f"{name}.media").read_text().strip()
    raw, end = decoder.raw_decode(media)
    review = json.loads(media[end:])
    a, b = (item["streams"][0] for item in (raw, review))
    if any(a[k] != b[k] for k in ("nb_read_frames", "duration", "r_frame_rate")):
        raise ValueError("Recording mismatch")
    frames = int(a["nb_read_frames"])
    if a["r_frame_rate"] != "15/1" or events[-1]["tick"] > (frames - 1) * 8 + 1:
        raise ValueError("Missing recording interval")
    files = [
        folder / n
        for n in (
            "summary.json",
            "telemetry.jsonl",
            "wrist-mount.json",
            "left-views-history.json",
            "seed-83911-raw.mp4",
        )
    ]
    files.extend(base / f"{name}.{ext}" for ext in ("csv", "mp4", "log"))
    (left,) = json.loads((folder / "left-views-history.json").read_text())
    report = folder / "seed-83911.json"
    if report.exists():
        files.extend([report, folder / "seed-83911-trace.json"])
        raw_report = json.loads(report.read_text())
        audit.update(
            return_error_rad=raw_report["return_joint_max_error_rad"],
            mass_kg=raw_report["parameters"]["materials"][0]["mass_kg"],
            one_pouch_checks=data["checks"],
        )
    audit.update(
        clock=data.get("rebuild_clock", "original"),
        frames=frames,
        duration_s=float(a["duration"]),
        lift_m=left["lift_m"],
        view_scores=left["scores"],
        carry=data["segments"].get("carry"),
        accepted_fits=sum(e["accepted"] for e in data["placement_inspections"]),
        inspections=len(data["placement_inspections"]),
        max_metric_hands=max(len(e.get("hands", [])) for e in events),
        projected_misses_of_prediction=sum(
            e.get("conflict_s") is not None and e.get("projected_2d_blocked") is False
            for e in events
        ),
        guard_latch_on_proceed=sum(
            r["guard_geometry"] == "latched" and r["action"] == "proceed" for r in rows
        ),
        sha256={f.name: digest(f) for f in files},
    )
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    print(
        json.dumps(
            [collect(p) for p in parser.parse_args().runs], indent=2, allow_nan=False
        )
    )
