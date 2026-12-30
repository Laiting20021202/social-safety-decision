"""Score the free-packet PhysX trace, independently of any hardware or rendering.

The numeric limits below qualify this fixture experiment only. The 20 mm
command is checked separately from the lowest point of the compliant film.
All distances are in metres, angular errors in degrees and times in seconds.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

# The archived 3-pouch scene model. Motion candidates must not silently
# substitute a rigid packet or a different bending law.
MODEL_SHA = {
    "soft_packet.py": "244a501e59c87ba44efed3bc49a5481955f9abbac4c55e2f68d7491c813afda8",
    "thin_pouch/fish_display.py": "2b1a560778c8ec54b86d778de27dd587249dbb2021c2eea30f8e5174e5ab64d4",
    "thin_pouch/fish_geometry.py": "5c1672c00a78d048ae50a3dc22cd5f8f1d0681c360b095e8fb1e6f5e71d007bc",
    "thin_pouch/laminate_body.py": "6066bb50f526520b6efb5d9fe161369614fd7d13ce2dfa0bfc8f946214d04fc3",
    "thin_pouch/semirigid_pouch.py": "950bb8ee8d7ed6330a9cf7f39f0c54660f4f3ea99d8611c90f74e04045c26d66",
}
EVENTS = (
    "close",
    "lift",
    "hold",
    "rise",
    "carry",
    "lower",
    "release",
    "retreat",
    "end",
)
OPEN_TIME = 0.65
CONTACT = 1e-5


def validate(spec, x, meta):
    e = spec["events"]
    times = np.asarray([0.0, *[e[name] for name in EVENTS]])
    if (
        not np.all(np.diff(times) > 0.0)
        or e["retreat"] < e["release"] + OPEN_TIME
        or e["end"] - e["retreat"] < 1.0
    ):
        raise ValueError("Missing, unordered or incomplete motion phases")
    names = [o["name"] for o in spec["obstacles"]]
    if names != x["fixtures"].tolist() or len(set(names)) != len(names):
        raise ValueError("Fixture channel order differs from the motion plan")
    hz = meta["hz"]
    t = x["t"]
    if (
        hz not in (240, 480)
        or len(t) != round(e["end"] * hz) + 1
        or not np.allclose(t, np.arange(len(t)) / hz, atol=1e-9, rtol=0)
    ):
        raise ValueError("Incomplete time coverage or unexpected physics step")
    shapes = {
        "tcp": (7,),
        "pad0": (7,),
        "pad1": (7,),
        "ps": (7, 3),
        "Rs": (7, 3, 3),
        "force": (2,),
        "band_force": (2, 7),
        "fixture_force": (len(names),),
        "pad_fixture": (2, len(names)),
        "bottom": (),
        "fold": (6,),
        "servo": (2, 3),
    }
    for key, shape in shapes.items():
        if x[key].shape != (len(t), *shape) or not np.isfinite(x[key]).all():
            raise ValueError(f"Malformed trace channel {key}")
    for key in ("band_force", "pad_fixture", "fixture_force"):
        if np.any(x[key] < 0):
            raise ValueError(f"Negative contact magnitude in {key}")
    if not np.allclose(x["force"], x["band_force"].sum(2), atol=1e-8, rtol=0):
        raise ValueError("Inconsistent band contacts")
    r = x["Rs"]
    if not np.allclose(r.swapaxes(-1, -2) @ r, np.eye(3), atol=1e-6) or np.any(
        np.linalg.det(r) < 0
    ):
        raise ValueError("Invalid band rotations")
    for key in ("tcp", "pad0", "pad1"):
        if not np.allclose(np.linalg.norm(x[key][:, 3:], axis=1), 1.0, atol=1e-5):
            raise ValueError(f"Invalid quaternion in {key}")
    return names


def top(box):
    """Highest physical corner, including rotated stops."""
    return float(
        box["center"][2]
        + abs(np.asarray(box.get("rot", np.eye(3)))[2]) @ box["size"] / 2
    )


def evaluate(data, x):
    spec = json.loads(data)
    meta = json.loads(str(x["metadata"]))
    digest = hashlib.sha256(data).hexdigest()
    if meta["input_sha256"] != digest:
        raise ValueError("Trace input SHA-256 does not match the plan")
    names = validate(spec, x, meta)
    e = spec["events"]
    t = x["t"]
    boxes = {box["name"]: box for box in spec["obstacles"]}
    shelf = top(boxes["shelf"])
    stop = max(top(boxes[name]) for name in ("front_stop", "rear_stop"))

    def ticks(start, end):
        m = (t >= start) & (t < end)
        if not m.any():
            raise ValueError("No physics samples in phase")
        return m

    pinch = ticks(e["lift"] - 0.2, e["lift"])
    test = ticks(e["hold"], e["rise"])
    loaded = ticks(e["lift"], e["release"])
    transfer = ticks(e["carry"], e["lower"])
    opened = t >= e["release"] + OPEN_TIME
    withdraw = t >= e["retreat"]
    final = t >= t[-1] - 1.0
    z = x["bottom"]
    ps = x["ps"]
    r = x["Rs"]
    centers = ps.mean(1)
    # The centre of the welded lower edge is 12 mm from band 0's centre.
    # Compare its XY against the target foot, not against the tilted bag centre.
    foot = ps[:, 0] - 0.012 * r[:, 0, :, 2]
    foot_error = np.linalg.norm(foot[:, :2] - np.asarray(spec["target"])[:2], axis=1)
    tcp = x["tcp"]
    route = np.asarray(spec["tcp"], float)
    ref_pos = np.column_stack([np.interp(t, route[:, 0], v) for v in route[:, 1:4].T])
    ref_rot = Slerp(route[:, 0], Rotation.from_quat(route[:, 4:]))(
        np.clip(t, route[0, 0], route[-1, 0])
    )
    tip_rot = Rotation.from_quat(tcp[:, 3:])
    tcp_lift = tcp[test, 2].mean() - tcp[pinch, 2].mean()
    film_lift = z[test].min() - z[pinch].mean()
    fixture = x["fixture_force"]
    support = fixture[:, names.index("shelf")] > CONTACT
    bilateral = x["force"].min(axis=1) > 0.05
    relative = tip_rot.inv().apply(centers - tcp[:, :3])
    slip = np.linalg.norm(relative - relative[pinch].mean(0), axis=1)
    fold = np.degrees(
        Rotation.from_matrix(
            (r[:, :-1].swapaxes(-1, -2) @ r[:, 1:]).reshape(-1, 3, 3)
        ).magnitude()
    ).reshape(-1, 6)
    if not np.allclose(fold, x["fold"], atol=1.0e-5):
        raise ValueError("Recorded bend differs from adjacent-band rotations")
    total_bend = np.degrees(
        Rotation.from_matrix(r[:, 0].transpose(0, 2, 1) @ r[:, -1]).magnitude()
    )
    tilt = np.degrees(np.arccos(r[:, :, 2, 2].clip(-1.0, 1.0)))
    # The printed side is -X in the packet frame and faces the aisle (-X).
    yaw = np.degrees(np.arctan2(r[:, :, 1, 0], r[:, :, 0, 0]))
    gap = np.linalg.norm(x["pad0"][:, :3] - x["pad1"][:, :3], axis=1) - x["pad_size"][1]
    drift = np.linalg.norm(centers[opened] - centers[opened][0], axis=1)
    retreat_drift = np.linalg.norm(centers[withdraw] - centers[withdraw][0], axis=1)
    clear = z[transfer].min() - stop
    guides = [i for i, name in enumerate(names) if name.startswith("feed_")]
    touches = fixture[:, guides].max(axis=1, initial=0) > CONTACT
    checks = {
        "plan_sha256": True,
        "packet_model": all(meta["sources"].get(k) == v for k, v in MODEL_SHA.items())
        and int(x["seed"]) == meta["seed"] == meta["material"]["seed"],
        "tcp_replay": np.max(abs(tcp[:, :3] - ref_pos)) < 1e-6
        and (tip_rot.inv() * ref_rot).magnitude().max() < 1e-5,
        "pinch": bilateral[pinch].all(),
        "test_lift_20mm": abs(tcp_lift - 0.020) < 0.0005
        and film_lift > 0.010
        and z[test].min() > top(boxes["feed"]) + 0.010
        and not np.any(fixture[test, names.index("feed")] > CONTACT),
        "held": bilateral[loaded].all() and slip[loaded].max() < 0.015,
        "limited_bend": fold.max() <= 5.0 and total_bend.max() <= 10.0,
        "stop_clearance": clear > 0.005 and not np.any(fixture[transfer] > CONTACT),
        "pads_clear": not np.any(x["pad_fixture"] > CONTACT),
        "released": x["force"][opened].max() <= CONTACT
        and gap[opened].min() >= 2 * meta["gap_mm"] / 1000 - 0.002,
        "shelf": abs(z[opened] - shelf).max() < 0.002
        and support[opened].mean() > 0.95
        and support[final].mean() > 0.95
        and support[-1],
        "slot": foot_error[withdraw].max() < 0.015,
        "facing": np.max(abs(yaw[opened])) <= 10.0 and tilt[opened].max() <= 30.0,
        "stable": drift.max() < 0.004 and retreat_drift.max() < 0.004,
    }
    # Keep per-phase evidence, including contacts with the source guides. A
    # lateral touch during the probe is distinct from resting on the feed deck.
    phase = {}
    for name, a, b in zip(
        ("approach", *EVENTS[:-1]),
        [0.0, *[e[k] for k in EVENTS[:-1]]],
        [*[e[k] for k in EVENTS[:-1]], t[-1] + 0.5 / meta["hz"]],
    ):
        m = ticks(a, b)
        phase[name] = {
            "samples": int(m.sum()),
            "min_bottom_m": float(z[m].min()),
            "max_adjacent_bend_deg": float(fold[m].max()),
            "bilateral_fraction": float(bilateral[m].mean()),
            "pouch_contacts": {
                name: int(c)
                for name, c in zip(names, (fixture[m] > CONTACT).sum(0))
                if c
            },
            "pad_contacts": {
                name: int(c)
                for name, c in zip(names, (x["pad_fixture"][m].max(1) > CONTACT).sum(0))
                if c
            },
        }
    return {
        "passed": all(checks.values()),
        "checks": {k: bool(v) for k, v in checks.items()},
        "first_failure": next((k for k, v in checks.items() if not v), None),
        "motion_authorized": False,
        "scope": "Isaac 4.5 free laminate and force-driven pads only",
        "input_sha256": digest,
        "model": meta,
        "phase": phase,
        "tcp_test_lift_m": tcp_lift,
        "min_test_lift_m": film_lift,
        "min_test_feed_clearance_m": z[test].min() - top(boxes["feed"]),
        "test_guide_contact_fraction": touches[test].mean(),
        "bilateral_fraction": bilateral[loaded].mean(),
        "max_relative_shift_m": slip[loaded].max(),
        "max_adjacent_bend_deg": fold.max(),
        "max_end_to_end_bend_deg": total_bend.max(),
        "peak_bend_time_s": t[np.argmax(fold.max(1))],
        "min_stop_clearance_m": clear,
        "min_shelf_clearance_m": z[transfer].min() - shelf,
        "pad_fixture_contact_ticks": int(
            np.count_nonzero(x["pad_fixture"].max((1, 2)) > CONTACT)
        ),
        "pre_release_bottom_gap_m": z[loaded][-1] - shelf,
        "min_open_gap_m": gap[opened].min(),
        "fully_open_to_end_s": t[-1] - e["release"] - OPEN_TIME,
        "shelf_contact_fraction": support[opened].mean(),
        "max_shelf_error_m": abs(z[opened] - shelf).max(),
        "max_open_drift_m": drift.max(),
        "max_retreat_drift_m": retreat_drift.max(),
        "max_open_absolute_yaw_deg": abs(yaw[opened]).max(),
        "max_open_tilt_deg": tilt[opened].max(),
        "final_center_yaw_deg": yaw[-1, 3],
        "final_center_tilt_deg": tilt[-1, 3],
        "final_foot_m": foot[-1].tolist(),
        "final_bottom_m": z[-1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("plan", "trace", "result"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    try:
        with np.load(args.trace, allow_pickle=False) as trace:
            report = evaluate(args.plan.read_bytes(), dict(trace))
    except (ValueError, KeyError, IndexError, TypeError) as error:
        report = {
            "passed": False,
            "motion_authorized": False,
            "first_failure": "invalid_evidence",
            "reason": str(error),
        }
    report["trace_sha256"] = hashlib.sha256(args.trace.read_bytes()).hexdigest()
    args.result.parent.mkdir(parents=True, exist_ok=True)
    args.result.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("CONTACT_EVALUATION", report["passed"], report["first_failure"])
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
