"""Exercise seven_step's Route with synthetic E packets, without the server or ROS."""

import argparse
import json
from pathlib import Path

import numpy as np
from common import HERE, SITE, digest, read
from guard import ARM, CAMERAS, ORDER, VOXEL_CLEAR_NS, Route, projector

from cod_motion import join_knots, split_segments


def require(ok, why):
    if not ok:
        raise ValueError(why)


def commands(segments):
    for phase, k in split_segments(segments):
        segment = segments[{"APPROACH": 0, "RETURN": 2}.get(phase, 1)]
        q = np.array([*segment["left"], *k[0, 1:8], segment["finger"], 0.0], float)
        require(
            q.shape == (16,) and np.isfinite(q).all(), "Invalid simulated joint vector"
        )
        if phase == "APPROACH":
            yield {"phase": "OPEN", "kind": "grip", "target": 0.040}, q.copy()
        if phase == "TEST_LIFT":
            yield (
                {"phase": "CLOSE", "kind": "grip", "target": 0.0},
                np.r_[q[:14], 0.040, q[15]],
            )
        knots = join_knots(k, q[7:14])
        yield (
            {
                "phase": phase,
                "kind": "right",
                "joints": ARM[7:],
                "knots": knots.tolist(),
            },
            q.copy(),
        )
        if phase == "SEAT":
            q[7:14] = k[-1, 1:8]
            yield {"phase": "RELEASE", "kind": "grip", "target": 0.040}, q


def probe(route, q, seam_offset):
    """Advance a synthetic clock, with no physical feedback or control actions."""
    sweep = route.sweep
    now = route.created_ns
    step = 0

    def poll(center=None, fault=None, half=0.024):
        nonlocal now
        now += 60_000_000
        stamp = now - 12_000_000
        if fault == "expired_pair":
            now += route.hand_limit
        stamps = [stamp, stamp + 1_000_000]
        row = {
            "serials": CAMERAS,
            "stamps": stamps,
            "camera_pair_valid": True,
            "veto": False,
            "hand_epoch": 0,
            "hands": [],
            "wrist_boxes": [],
        }
        if center is not None:
            row.update(hand_epoch=stamp, hands=[[7, 12, 30, 32]])
            if fault != "missing":
                pair = (
                    [t - route.hand_limit for t in stamps]
                    if fault == "stale"
                    else stamps
                )
                row["hand_voxels"] = {
                    "stamps": pair,
                    "hand_epoch": min(pair),
                    "image_boxes": [row["hands"], []],
                    "unresolved": [[], []],
                    "voxels": 1,
                    "voxel_centers_m": [center.tolist()],
                    "boxes_m": [[(center - half).tolist(), (center + half).tolist()]],
                }
        return route.evaluate(row, q, now, qualified=True)

    def clear_window():
        for _ in range(40):
            result = poll()
            if result["clear"]:
                require(
                    result["clear_span_ms"] * 1e6 >= VOXEL_CLEAR_NS,
                    "Hand hold released too soon",
                )
                return result["clear_span_ms"]
        raise ValueError("Withdrawal did not clear the hand hold")

    require(
        [poll()["clear"] for _ in range(3)] == [False, False, True],
        "Expected three fresh no-hand RGB pairs to clear",
    )
    outside = np.array([0.48, 0.34, 0.25])
    off = poll(outside)
    require(
        off["clear"] and off["hand_decision"] == "SEPARATED", "Off-path control failed"
    )
    blocked = {}
    for fault, reason in (
        ("missing", "HAND / 3D UNKNOWN"),
        ("stale", "HAND / EXPOSURE MISMATCH"),
        ("expired_pair", "RGB STALE"),
    ):
        res = poll(outside, fault)
        require(
            not res["clear"] and res["reason"] == reason,
            f"{fault} localization accepted",
        )
        blocked[fault] = res["reason"]
        clear_window()

    loaded = route.label in {"CLOSE", "TEST_LIFT", "RISE", "OUT", "SEAT", "RELEASE"}
    require(
        loaded == route.trace["payload_envelope"],
        f"Payload missing or unexpected in {route.label}",
    )
    target = "carried_pouch" if loaded else "openarm_right_right_finger"
    k = sweep.components.index(target)
    base = np.linalg.inv(sweep.optical)

    def in_base(sample, offset):
        c = (base @ np.r_[sweep.parts[0][sample, k], 1.0])[:3]
        return (
            c
            + base[:3, :3]
            @ sweep.parts[1][sample, k]
            @ sweep.voxel_rotation[k]
            @ offset
        )

    offset = [0.0, 0.0, 0.0]
    if loaded:
        require(
            np.allclose(sweep.voxel_half[k], [0.040, 0.085, 0.130]),
            "Wrong pouch envelope",
        )
        # Use the far side of the body, above the workspace veto for RISE and OUT.
        z = 0.117 if route.label in ("RISE", "OUT") else -0.110
        offset = [0.015, 0.065, z]
    center = in_base(-1, offset)
    if route.plan["kind"] == "right":
        step = int(0.15 * sweep.samples)
        route.sent = sweep.sent_time = float(sweep.times[step])
        q[:14] = sweep.joints[step]
    frames = sweep.project.model.frames(dict(zip(ORDER, q, strict=True)))
    tcp = np.linalg.solve(
        frames["openarm_body_link0"], frames["openarm_right_hand_tcp"]
    )[:3, 3]
    hit = poll(center)
    require(
        not hit["clear"] and hit["hand_decision"] == "INTERSECTS" and hit["box_hit"],
        f"{route.label} missed the hand box",
    )
    if target == "carried_pouch":
        require(
            hit["box_hit"]["component"] == target, f"{route.label} did not hit payload"
        )
    recovered = clear_window()
    past = seam = None
    if route.label in ("RISE", "OUT"):
        v = hit["voxel_hit"]
        require(
            not hit["zone_hit"]
            and v
            and v["component"] == target
            and not v["measured"]
            and v["route_sample"] > step,
            "Expected occupied cell on future pouch only",
        )
    if route.label == "OUT":
        # Also check an upper point on the yawed seam, away from the fingers.
        point = in_base(-1, seam_offset + [0.0, 0.0, 0.117])
        result = poll(point)
        v = result["voxel_hit"]
        require(
            not result["clear"]
            and not result["zone_hit"]
            and result["box_hit"]
            and result["box_hit"]["component"] == target
            and v
            and v["component"] == target
            and not v["measured"]
            and v["route_sample"] > step,
            "Missing future side-seam contact",
        )
        seam = {
            "center_m": point.round(5).tolist(),
            "box_hit": result["box_hit"],
            "voxel_hit": v,
            "work_zone_veto": bool(result["zone_hit"]),
        }
        clear_window()
        # Place one occupied cell at a passed corner of the conservative
        # envelope. The workspace veto still applies after the sweep clears.
        prior = in_base(0, [-0.035, 0.078, -0.116])
        q[:14] = sweep.joints[-1]
        route.sent = sweep.sent_time = float(sweep.times[-1])
        answer = poll(prior, half=0.008)
        full = sweep.metric_hit(answer["boxes_mm"], q[:15], remaining=False)
        require(
            full
            and full["component"] == target
            and answer["hand_decision"] == "SEPARATED"
            and answer["zone_hit"]
            and not answer["clear"],
            "Incorrect passed-volume handling",
        )
        past = {
            "center_m": prior.round(5).tolist(),
            "box_half_m": 0.008,
            "full_path_hit": full["component"],
            "remaining": answer["hand_decision"],
            "veto": answer["reason"],
        }
    return {
        "version": route.plan["version"],
        "samples": sweep.samples,
        "payload_extent_m": route.trace["payload_extent_m"],
        "no_hand_clear": True,
        "off_path_clear": off["clear"],
        "blocked": blocked,
        "progress_s": round(hit["progress"], 4),
        "probe_center_m": center.round(5).tolist(),
        "probe_to_current_tcp_mm": round(float(np.linalg.norm(center - tcp) * 1000), 2),
        "reason": hit["reason"],
        "box_hit": hit["box_hit"],
        "voxel_hit": hit["voxel_hit"],
        "work_zone_veto": bool(hit["zone_hit"]),
        "clear_after_ms": recovered,
        "side_seam": seam,
        "passed_volume": past,
    }


def check_envelope(data, transform):
    """Check body and yawed side seam independently against the F enclosure."""
    seam = data["seam"]
    angle = np.deg2rad(seam["yaw_deg"])
    c, s = np.cos(angle), np.sin(angle)
    yaw = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    tool = yaw @ np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
    size = np.asarray(data["pouch_size"])
    seam_size = np.asarray(seam["size"])
    require(
        size.shape == seam_size.shape == (3,)
        and np.all(size > 0)
        and np.all(seam_size > 0),
        "Invalid package dimensions",
    )
    grasp = np.r_[size[:2] / 2.0, 0.0] + 0.024 * yaw[:, 0]
    # The arm points into the angled seam. The box stays parallel to the shelf.
    body = grasp - tool @ transform[:3, 3]
    edge = body + seam["center"]
    require(
        np.allclose(seam["center"], -grasp + 0.007 * yaw[:, 0], atol=1e-8)
        and np.isclose(seam_size[0], 0.034),
        "Wrong side seam attachment",
    )
    half = np.array([0.040, 0.085, 0.130])
    require(
        np.allclose(tool @ transform[:3, :3], np.eye(3), atol=1e-9)
        and np.allclose(body, [0.015 + (size[0] - 0.024) / 2.0, 0.010, 0.0], atol=1e-8),
        "Wrong TCP to pouch transform",
    )
    require(
        np.all(abs(body) + size / 2.0 <= half + 1e-9), "Body exceeds reserved envelope"
    )
    require(
        np.all(abs(edge) + abs(yaw) @ (seam_size / 2.0) <= half + 1e-9),
        "Side seam exceeds reserved envelope",
    )
    return edge


def check(source):
    data = json.loads(source.read_text())
    require(data["urdf_sha256"] == digest(SITE / "native.urdf"), "Robot model mismatch")
    req = read("request.json")
    req["chest"]["base_from_chest"] = read("mount.json")["base_from_chest"]
    req["chest"]["K"] = (
        np.asarray(read("intrinsics.json")["camera1"]["K"]).reshape(3, 3).tolist()
    )
    project = projector(req)
    seam_offset = check_envelope(data, project.bag)
    phases = {}
    for version, (plan, q) in enumerate(commands(data["segments"]), 1):
        plan.update(pickup=True, version=version)
        route = Route(project, req["chest"], plan, q, experiment=True)
        phases[route.label] = probe(route, q, seam_offset)
    return {
        "scope": "Offline Route.evaluate only. Synthetic E, synthetic encoder positions and time. "
        "No server, controller, replan or hardware test.",
        "motion_authority": False,
        "input_sha256": digest(source),
        "guard_sha256": digest(HERE / "guard.py"),
        "sweep_sha256": digest(HERE / "hardware/retail_grasp/active/sweep.py"),
        "urdf_sha256": digest(SITE / "native.urdf"),
        "mount_sha256": digest(SITE / "mount.json"),
        "tcp_from_envelope": project.bag.tolist(),
        "phases": phases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    report = check(args.source)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Synthetic hand regression passed", list(report["phases"]))
