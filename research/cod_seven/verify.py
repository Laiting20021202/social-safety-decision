"""Replay a recorded seven-band pouch and both arms through offline MoveIt/FCL."""

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from plan import MODEL, RUN, Robot, check_motion, curve, recording, require, sha
from scipy.spatial.transform import Rotation

SRDF = "dba73d593eb3e8fd0f2a6eb3ffac360000e61fa38a8b6edb63fffef9e6755816"
BANDS = 7
# URDF finger joint origin minus the original PinchPad mount on that finger.
PAD_ORIGIN_M = 0.006 - 0.0052


def rotations(a):
    a = np.asarray(a, dtype=float)
    require(
        a.shape[-2:] == (3, 3)
        and np.allclose(a.swapaxes(-2, -1) @ a, np.eye(3), atol=1e-5)
        and np.allclose(np.linalg.det(a), 1.0, atol=1e-5),
        "Invalid rotation",
    )
    return a


def read_trace(path, plan, input_sha):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        require(meta["input_sha256"] == input_sha, "Trace belongs to another plan")
        require(
            meta.get("frame", plan["frame"]) == plan["frame"], "Trace frame mismatch"
        )
        require(
            data["fixtures"].tolist() == [o["name"] for o in plan["obstacles"]],
            "Fixture mismatch",
        )
        hz = meta["hz"]
        t = data["t"]
        require(
            hz in (240, 480)
            and t.ndim == 1
            and len(t) == round(plan["events"]["end"] * hz) + 1
            and np.allclose(t, np.arange(len(t)) / hz, rtol=0, atol=1e-9),
            "Missing physics ticks",
        )
        ps, rs = data["ps"], rotations(data["Rs"])
        require(
            ps.shape == (len(t), BANDS, 3) and rs.shape == (len(t), BANDS, 3, 3),
            "Wrong pouch shape",
        )
        bands = np.concatenate((ps, rs.reshape(len(t), BANDS, 9)), axis=2).reshape(
            len(t), 12 * BANDS
        )
        left, right, tcp = data["pad0"], data["pad1"], data["tcp"]
        require(
            left.shape == right.shape == tcp.shape == (len(t), 7)
            and np.allclose(data["pad_size"], [0.028, 0.009, 0.038]),
            "Unexpected pad geometry",
        )
        # The URDF mimic joint gives equal travel on both sides. Use full
        # pad-centre separation, including pad thickness, without clipping.
        finger = np.linalg.norm(left[:, :3] - right[:, :3], axis=1) / 2 - PAD_ORIGIN_M
    return t, bands, finger, tcp, hz


def motion_stats(robot, knots, joints, times, tcp):
    """Validate the JTC cubic and compare FK with the actual trace at every tick."""
    scale, speed, accel = check_motion(knots)
    points, rotations = zip(*(robot.pose(q) for q in joints))
    p = np.asarray(points)
    r = Rotation.concatenate(rotations)
    pos_err = np.linalg.norm(p - tcp[:, :3], axis=1).max()
    rot_err = (r * Rotation.from_quat(tcp[:, 3:]).inv()).magnitude().max()
    require(pos_err <= 0.0001 and rot_err <= 0.001, "Trace TCP differs from FK")
    dt = np.diff(times)
    v = (np.linalg.norm(np.diff(p, axis=0), axis=1) / dt).max()
    w = ((r[:-1] * r[1:].inv()).magnitude() / dt).max()
    return {
        "duration_s": float(knots[-1, 0]),
        "rad_s": speed.tolist(),
        "rad_s2": float(accel),
        "m_s": float(v),
        "rotation_rad_s": float(w),
        "tcp_error_m": float(pos_err),
        "tcp_error_rad": float(rot_err),
        "within_limits": bool(scale <= 1.000001 and v <= 0.30001 and w <= 0.45001),
    }


def trajectory(robot, plan, reference, trace):
    segs = plan["segments"]
    require(
        [s["phase"] for s in segs] == ["APPROACH", "OUT", "RETURN"],
        "Wrong joint segments",
    )
    events = plan["events"]
    starts = np.array([0.0, events["lift"], events["retreat"]])
    end = events["end"]
    require(
        0 <= events["close"] < starts[1] <= events["release"] < starts[2] <= end,
        "Event order",
    )
    paths = [curve(s["knots"]) for s in segs]
    require(all(p.x[0] == 0 for p in paths), "Nonzero joint segment start")
    home = reference["OUT"]["trajectory"]["knots"][0][1:8]
    require(
        np.allclose(paths[0](0.0), home)
        and np.allclose(paths[-1](paths[-1].x[-1]), home),
        "Wrong seven-step start or return",
    )
    for j in range(2):
        require(
            np.allclose(paths[j](paths[j].x[-1]), paths[j + 1](0.0), atol=1e-5),
            "Joint discontinuity",
        )
    stops = np.array([events["close"], events["release"], end])
    require(
        np.all(starts + [p.x[-1] for p in paths] <= stops + 1e-5),
        "Joint segments overlap",
    )
    t, bands, finger, tcp, _hz = trace
    blocks, labels, clock, stats = [], [], [], {}

    def append(phase, stamps, joints, pouch):
        labels.extend([phase] * len(stamps) if isinstance(phase, str) else phase)
        clock.extend(stamps)
        blocks.append(
            np.column_stack((joints, np.broadcast_to(pouch, (len(stamps), 12 * BANDS))))
        )

    def left_stage(phase, idx):
        r = reference[phase]
        require(
            r["trajectory"]["joints"]
            == [f"openarm_left_joint{i}" for i in range(1, 8)],
            "Wrong left joint order",
        )
        f = curve(r["trajectory"]["knots"])
        ti = np.linspace(0.0, f.x[-1], int(np.ceil(f.x[-1] * 100)) + 1)
        right = np.broadcast_to(r["q16"][7:15], (len(ti), 8))
        append(
            "RAISE" if idx == 0 else "LOWER_LEFT",
            ti - ti[-1] if idx == 0 else ti + end,
            np.c_[f(ti), right],
            bands[idx],
        )

    # Keep the first/last packet geometry fixed outside the physics recording.
    left_stage("RAISE", 0)
    first = np.r_[segs[0]["left"], paths[0](0.0)]
    append(
        "OPEN",
        np.zeros(45),
        np.c_[np.tile(first, (45, 1)), np.linspace(0.0, finger[0], 45)],
        bands[0],
    )
    indices = np.searchsorted(starts, t, side="right") - 1
    for i, s in enumerate(segs):
        phase = s["phase"]
        require(
            np.allclose(s["left"], reference["OUT"]["q16"][:7]),
            "Left observation pose changed",
        )
        mask = indices == i
        ts = t[mask]
        left = np.tile(s["left"], (len(ts), 1))
        right = paths[i](np.clip(ts - starts[i], 0.0, paths[i].x[-1]))
        stats[phase] = motion_stats(robot, np.asarray(s["knots"]), right, ts, tcp[mask])
        names = np.full(len(ts), phase, dtype="<U32")
        if i == 0:
            names[ts >= events["close"]] = "CLOSE"
        if i == 1:
            for name, start in sorted(s["spans"].items(), key=lambda x: x[1]):
                names[ts >= starts[i] + start] = name.upper()
            names[ts >= events["release"]] = "RELEASE"
        append(names, ts, np.c_[left, right, finger[mask]], bands[mask])
    left_stage("LOWER", -1)
    frames = np.asarray(np.vstack(blocks), dtype=np.float64, order="C")
    require(
        np.isfinite(frames).all() and frames.shape == (len(clock), 15 + 12 * BANDS),
        "Invalid sweep data",
    )
    return labels, np.asarray(clock), frames, stats


def header(obstacles, nrows):
    """ASCII fixture poses precede the native float64 frame matrix."""
    lines = [f"{len(obstacles)} {nrows} {BANDS}"]
    seen = set()
    for obj in obstacles:
        name = obj["name"]
        require(
            re.fullmatch(r"[a-zA-Z0-9_.-]+", name)
            and name not in seen
            and not name.startswith(("openarm_", "packet_band", "camera")),
            "Invalid or duplicate object id",
        )
        seen.add(name)
        size, center = np.asarray(obj["size"]), np.asarray(obj["center"])
        r = rotations(obj.get("rot", np.eye(3)))
        require(
            size.shape == center.shape == (3,)
            and np.all(size > 0)
            and r.shape == (3, 3),
            "Obstacle dimensions",
        )
        row = np.r_[size, center, r.flatten()]
        require(np.isfinite(row).all(), "Non-finite obstacle")
        lines.append(name + " " + " ".join(map(str, row)))
    return ("\n".join(lines) + "\n").encode()


def summarize(rows, labels, clock):
    require(
        rows and rows[-1] == f"CHECKED {2 * len(labels)}", "Incomplete MoveIt sweep"
    )
    by_pair = defaultdict(set)
    bad, bounds = set(), set()
    for row in rows:
        if row.startswith(("HIT ", "BOUND ")):
            typ, index, _, x, y = row.split()
            i = int(index)
            by_pair[(x, y)].add(i)
            (bad if typ == "HIT" else bounds).add(i)

    def interval(indices):
        if not indices:
            return None

        def at(i):
            return {"t_s": round(float(clock[i]), 7), "stage": labels[i], "frame": i}

        return {
            "first": at(min(indices)),
            "last": at(max(indices)),
            "frames": len(indices),
        }

    def windows(indices):
        frames = sorted(indices)
        gaps = [i for i in range(1, len(frames)) if frames[i] - frames[i - 1] != 1]
        return [interval(frames[a:b]) for a, b in zip([0, *gaps], [*gaps, len(frames)])]

    return {
        "collision": interval(bad),
        "bounds": interval(bounds),
        "pairs": [
            dict(parts=list(pair), windows=windows(indices), **interval(indices))
            for pair, indices in by_pair.items()
        ],
    }


def verify(args):
    raw = args.plan.read_bytes()
    plan_sha = hashlib.sha256(raw).hexdigest()
    plan = json.loads(raw)
    site = args.seven.resolve() / "site"
    urdf = site / "native.urdf"
    require(sha(args.srdf) == SRDF, "SRDF changed")
    require(
        sha(urdf) == MODEL and plan.get("urdf_sha256", MODEL) == MODEL, "URDF changed"
    )
    require(plan["frame"] == "openarm_body_link0", "Unexpected coordinate frame")
    require(plan["source"] == RUN, "Wrong seven-step recording")
    reference = recording(args.seven, Path.home() / ".local/state/laiting-seven")
    routes = {k: v["id"] for k, v in reference.items()}
    require(plan.get("routes", routes) == routes, "Route mismatch")
    subprocess.run(
        ["sha256sum", "--quiet", "-c", site / "meshes.sha256"],
        cwd=site / "description",
        check=True,
    )
    trace_sha = sha(args.trace)
    trace = read_trace(args.trace, plan, plan_sha)
    require(trace_sha == sha(args.trace), "Trace changed during load")
    labels, clock, frames, stats = trajectory(Robot(args.seven), plan, reference, trace)
    payload = header(plan["obstacles"], len(frames)) + frames.tobytes()
    with tempfile.TemporaryDirectory() as folder:
        model = Path(folder) / "robot.urdf"
        model.write_text(
            urdf.read_text().replace(
                "package://openarm_description/", (site / "description").as_uri() + "/"
            )
        )
        res = subprocess.run(
            [args.binary.resolve(), model, args.srdf],
            input=payload,
            stdout=subprocess.PIPE,
            check=True,
        )
    hits = summarize(res.stdout.decode().splitlines(), labels, clock)
    clear = not hits["collision"] and not hits["bounds"]
    within_limits = all(s["within_limits"] for s in stats.values())
    t, _, finger, _, hz = trace
    return dict(
        passed=clear and within_limits,
        clear=clear,
        within_limits=within_limits,
        motion_authorized=False,
        input_sha256=plan_sha,
        trace_sha256=trace_sha,
        srdf_sha256=SRDF,
        urdf_sha256=MODEL,
        source=RUN,
        routes=routes,
        frame=plan["frame"],
        packet_bands=BANDS,
        band_box_m=[0.014, 0.118, 0.024],
        obstacles=len(plan["obstacles"]),
        camera_size_m=[0.2, 0.2, 0.16],
        left_finger_limits_m=[0.0, 0.044],
        right_finger_trace_range_m=[float(finger.min()), float(finger.max())],
        time_origin="APPROACH start",
        prepost_hz=100,
        trace_hz=hz,
        main_frames=len(t),
        frames=len(labels),
        checked_states=2 * len(labels),
        stages=Counter(labels),
        stats=stats,
        **hits,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("seven", "plan", "trace", "srdf", "binary", "output"):
        ap.add_argument(name, type=Path)
    args = ap.parse_args()
    report = verify(args)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
