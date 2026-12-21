"""Check model, JTC cubics, bottle reference and offline MoveIt collision scene."""

import argparse
import io
import json
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from plan import (
    DIRECTION,
    FORWARD,
    LAND,
    Robot,
    check_motion,
    curve,
    grasp_offset,
    recording,
    require,
    sha,
)

SRDF = "dba73d593eb3e8fd0f2a6eb3ffac360000e61fa38a8b6edb63fffef9e6755816"


def samples(knots):
    f = curve(knots)
    t = np.linspace(0.0, f.x[-1], int(np.ceil(f.x[-1] * 100)) + 1)
    return t, f(t)


def validate(robot, plan, reference):
    obstacles = {b["name"]: b for b in plan["obstacles"]}
    shelf = obstacles["shelf"]
    deck = shelf["center"][2] + shelf["size"][2] / 2
    lip = shelf["center"][0] - shelf["size"][0] / 2
    start = plan["pouch_center"]
    size = np.asarray(plan["pouch_size"])
    final = [LAND[0], start[1], deck + size[2] / 2]
    output = io.StringIO()
    print(len(obstacles), file=output)
    for name, box in obstacles.items():
        print(name, *box["center"], *box["size"], file=output)
    seam = plan["seam"]
    require(
        np.allclose(size[1:], [0.136, 0.26])
        and np.allclose(seam["size"], [0.034, 0.004, 0.260])
        and seam["yaw_deg"] == 35
        and np.allclose(seam["center"], -grasp_offset(size[0]) + 0.007 * DIRECTION),
        "Wrong seam",
    )
    print(size[0], *seam["center"], *seam["size"], seam["yaw_deg"], file=output)
    counts = Counter()
    stats = {}

    def sample(name, time, left, right, width, placed=False):
        # Check both limits of the passive left gripper.
        for lf in (0.0, 0.044):
            print(name, time, *left, lf, *right, width, file=output)
            if not counts[name]:
                print(*(final if placed else start), file=output)
            counts[name] += 1

    def left_stage(phase):
        r = reference[phase]
        q = r["q16"]
        t, joints = samples(r["trajectory"]["knots"])
        for ti, left in zip(t, joints):
            sample(phase, ti, left, q[7:14], q[14], phase == "LOWER")

    def grip(phase, left, right, before, after):
        for i, w in enumerate(np.linspace(before, after, 45)):
            sample(phase, i, left, right, w, phase == "RELEASE")

    left_stage("RAISE")
    prev = None
    for seg in plan["segments"]:
        phase, left, finger = seg["phase"], seg["left"], seg["finger"]
        k = np.array(seg["knots"])
        t, states = samples(k)
        scale, speed, acc = check_motion(k)
        require(
            scale <= 1.000001
            and np.all(states >= robot.lo)
            and np.all(states <= robot.hi),
            f"{phase} joint motion out of bounds",
        )
        if prev is not None:
            require(np.allclose(prev, states[0]), f"{phase} discontinuous")
        prev = states[-1]
        if phase == "APPROACH":
            grip("OPEN", left, states[0], 0.0, finger)
        if phase == "OUT":
            grip("CLOSE", left, states[0], 0.040, finger)
        pos, rot = [], []
        for ti, q in zip(t, states):
            label = phase
            if phase == "OUT" and ti < seg["spans"]["hold"]:
                label = "LIFT"
            sample(label, ti, left, q, finger, phase == "RETURN")
            p, r = robot.pose(q)
            pos.append(p)
            rot.append(r)
        pos = np.stack(pos)
        from scipy.spatial.transform import Rotation

        r = Rotation.concatenate(rot)
        vmax = np.max(np.linalg.norm(np.diff(pos, axis=0), axis=1) / np.diff(t))
        wmax = np.max((r[:-1] * r[1:].inv()).magnitude() / np.diff(t))
        require(
            vmax <= 0.30001 and wmax <= 0.45001, f"{phase} TCP too fast: {vmax}, {wmax}"
        )
        stats[phase] = {
            "duration_s": seg["duration"],
            "rad_s": speed.tolist(),
            "rad_s2": acc,
            "m_s": vmax,
            "rotation_rad_s": wmax,
            "start_mm": (pos[0] * 1000).round(2).tolist(),
            "end_mm": (pos[-1] * 1000).round(2).tolist(),
        }
        if phase == "OUT":
            require(
                np.max((r * FORWARD.inv()).magnitude()) < 0.001, "Tilt during transfer"
            )
            center = pos + r.apply(FORWARD.inv().apply(grasp_offset(size[0])))
            require(np.linalg.norm(center[0] - start) <= 0.0001, "Pickup misaligned")
            require(
                np.linalg.norm(center[-1] - final - np.array([0, 0, 0.005])) < 0.0001,
                "Release misaligned",
            )
            bottom = center[:, 2] - size[2] / 2
            crossing = abs(center[:, 0] - lip) < size[0] / 2
            # The right seam also passes the lip. It does not overlap the shortened stops.
            edge = center + seam["center"]
            edge_length = (
                DIRECTION[0] * seam["size"][0] + DIRECTION[1] * seam["size"][1]
            ) / 2
            crossing |= abs(edge[:, 0] - lip) < edge_length
            margin = bottom[crossing].min() - deck
            require(margin > 0.025, "Pouch crosses shelf lip too low")
            stop = obstacles["front_stop"]
            span = (
                abs(center[:, 0] - stop["center"][0]) < (size[0] + stop["size"][0]) / 2
            )
            above = bottom[span].min() - (stop["center"][2] + stop["size"][2] / 2)
            require(above > 0.015, "Too close to front stop")
            require(
                edge[:, 1].max() + 0.012 < stop["center"][1] - stop["size"][1] / 2,
                "Seam over stop",
            )
            roof = obstacles["upper"]
            upper_clearance = (
                roof["center"][2] - roof["size"][2] / 2 - max(center[:, 2]) - 0.13
            )
            require(upper_clearance > 0.020, "Insufficient headroom")
            stats["pouch"] = {
                "roof_clearance_mm": round(upper_clearance * 1000, 2),
                "seam_inset_mm": round(1000 * (edge[-1, 0] - edge_length - lip), 2),
                "front_stop_clearance_mm": round(above * 1000, 2),
                "lip_clearance_mm": round(1000 * margin, 2),
                "release_gap_mm": round(1000 * (bottom[-1] - deck), 2),
                "near_edge_inset_mm": round(1000 * (final[0] - size[0] / 2 - lip), 2),
                "settled_center_mm": (np.array(final) * 1000).round(2).tolist(),
            }
            grip("RELEASE", left, states[-1], finger, 0.040)
    left_stage("LOWER")
    return output.getvalue(), counts, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("seven", "srdf", "binary", "plan", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--state", type=Path, default=Path.home() / ".local/state/laiting-seven"
    )
    a = parser.parse_args()
    require(sha(a.srdf) == SRDF, "Recheck semantics for this SRDF")
    site = a.seven.resolve() / "site"
    subprocess.run(
        ["sha256sum", "--quiet", "-c", site / "meshes.sha256"],
        cwd=site / "description",
        check=True,
    )
    plan = json.loads(a.plan.read_text())
    ref = recording(a.seven, a.state)
    data, counts, stats = validate(Robot(a.seven), plan, ref)
    with tempfile.TemporaryDirectory() as tmp:
        model = Path(tmp) / "model.urdf"
        xml = (
            (site / "native.urdf")
            .read_text()
            .replace(
                "package://openarm_description/", (site / "description").as_uri() + "/"
            )
        )
        model.write_text(xml)
        res = subprocess.run(
            [a.binary.resolve(), model, a.srdf],
            text=True,
            input=data,
            stdout=subprocess.PIPE,
            check=True,
        )
        require(
            res.stdout.rstrip().endswith(f"checked {sum(counts.values())}"),
            res.stdout[-500:],
        )
    result = {
        "input_sha256": sha(a.plan),
        "srdf_sha256": SRDF,
        "urdf_sha256": plan["urdf_sha256"],
        "motion_authorized": False,
        "source": plan["source"],
        "routes": plan["routes"],
        "moveit_scene_counts": counts,
        "total": sum(counts.values()),
        "stats": stats,
    }
    print(json.dumps(result))
    a.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
