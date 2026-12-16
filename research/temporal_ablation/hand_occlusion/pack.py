"""Read a sealed Isaac run. Keep audit truth out of the paired model inputs."""

import argparse
import hashlib
import json
from pathlib import Path

from isaac_hand_evidence import metadata, read_experiment, stopped_at
from prepare import extract


def lines(path):
    with path.open() as f:
        for line in f:
            if line.startswith("{"):
                yield json.loads(line)


def pack(base, n, name):
    bag = base / "live" / name / "bag"
    ev = bag.parent / "evidence"
    info = metadata(bag)
    assert len(info["relative_file_paths"]) == len(info["files"])
    result = dict(name=name, attempt=n, messages=info["message_count"], files={})
    for file in info["relative_file_paths"]:
        with (bag / file).open("rb") as stream:
            sha = hashlib.sha256()
            for block in iter(lambda: stream.read(2**20), b""):
                sha.update(block)
        result["files"][file] = sha.hexdigest()
    sim = next(ev.glob("isaac-grasp-*"))
    events = [v for v in lines(sim / "isaac.log") if v.get("event", "").startswith("visitor_")]
    result["visitor"] = events
    if not events:
        result["excluded"] = "No visitor event"
        return result
    assert events[0]["event"] == "visitor_enter"
    meta = json.loads((ev / "run.json").read_text())
    assert meta["id"] == name and not meta["missing_topics"]
    result.update(meta)
    metric = bag.parent / "metrics.json"
    if not metric.exists():
        metric.write_text(json.dumps(dict(**meta, visitor=events), indent=2) + "\n")
    enter = events[0]["stamp_ns"]
    leave = next((v["stamp_ns"] for v in events if v["event"] == "visitor_exit"), 0)
    (base / "inputs").mkdir(exist_ok=True)
    extract((base / "inputs", (n, bag, enter, leave), True))
    trace, detections, joints, commands, lights = read_experiment(bag)
    joint = sorted(joints)
    # The worker logs hand_inference only on positive proposals. Timestamped
    # 2-D detector messages are required to classify silent updates as empty.
    source = base / "inputs" / f"{n:03d}" / "inputs.json"
    clean = json.loads(source.read_text())
    detections_by_t = {}
    for det in detections:
        stamp = det.get("stamps")
        if not det.get("camera_pair_valid") or not stamp or len(set(stamp)) != 1:
            continue
        boxes = [det["hands"], det["wrist_boxes"]]
        assert detections_by_t.setdefault(stamp[0], boxes) == boxes
    for f in clean["frames"]:
        worker = f.get("worker", f["logged"])
        seen = detections_by_t.get(f["t"])
        if worker and seen is not None:
            assert seen == f["boxes"]
        if seen is not None:
            f["boxes"] = seen
        f["worker"] = worker
        f["logged"] = worker or seen is not None
    # Store no simulator labels in the model input manifest.
    if (base / "predictions" / f"{n:03d}" / "record.json").exists():
        assert clean == json.loads(source.read_text()), "Use a new output for changed replay inputs"
    else:
        source.write_text(json.dumps(clean))
    result["checked"] = [v for v in trace if v.get("event") == "checked_carry"]
    result["detector_frames"] = {
        str(t): [len(x) for x in b]
        for t, b in detections_by_t.items()
        if enter <= t <= (leave or 2**63 - 1)
    }
    result["speeds"] = [[t, v] for t, v in joint if enter <= t <= (leave or 2**63 - 1)]
    result["alerts"] = []
    for i, (t, active) in enumerate(commands):
        if active and (i == 0 or not commands[i - 1][1]):
            end = next((s for s, b in commands[i:] if not b), 2**63 - 1)
            result["alerts"].append(
                dict(
                    command_ns=t,
                    settled_ns=stopped_at(joint, t, end),
                    clear_ns=end if end < 2**63 - 1 else None,
                )
            )
    result["stops"] = [v for v in trace if v.get("event") == "stop" and v.get("stopped")]
    result["contacts"] = {}
    for row in lines(sim / "physics.jsonl"):
        if row["stamp_ns"] < enter:
            continue
        for a, b in row["contacts"]:
            if "Shopper" in b:
                a, b = b, a
            if "Shopper" in a and ("OpenArm" in b or "Pouch1" in b):
                key = ("other" if "OtherShopper" in a else "primary") + (
                    "_arm" if "OpenArm" in b else "_payload"
                )
                result["contacts"].setdefault(key, dict(t=row["stamp_ns"], links=[a, b]))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("trials", nargs="+", help="One or more pairs of INDEX=FOLDER")
    args = p.parse_args()
    target = args.base / "audit"
    target.mkdir(exist_ok=True)
    for spec in args.trials:
        idx, name = spec.split("=")
        result = pack(args.base, int(idx), name)
        (target / f"{int(idx):03d}.json").write_text(json.dumps(result, indent=2) + "\n")
        print(
            name,
            result.get("alerts"),
            list(result.get("contacts", {})),
            result.get("excluded"),
            flush=True,
        )
