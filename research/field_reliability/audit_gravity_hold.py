"""Compare a recorded V10 joint reference and measured pose with the lab gravity model."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from xml.etree import ElementTree

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "hardware/retail_grasp"))
from kinematics import Model, transform


def terminal_sample(trace, side, stage, names):
    """Select the last occurrence of the phase, preserving gaps and the final dwell."""
    samples = []
    previous_stage = None
    for line in trace:
        row = json.loads(line)
        if row["side"] != side:
            continue
        if row["stage"] == stage:
            if previous_stage != stage:
                samples.clear()
            if sorted(row["names"]) != sorted(names):
                raise ValueError("Expected the seven named joints of the selected arm")
            order = [row["names"].index(name) for name in names]
            for field in ("q", "v", "q_ref", "v_ref"):
                values = np.asarray(row[field], dtype=float)
                if values.shape != (7,) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid {field} in the tracking record")
                row[field] = values[order]
            effort = row.get("joint_state_effort")
            row["effort"] = None
            row["effort_stamp_ns"] = None
            stamp_ns = row.get("t_ns", round(row["t"] * 1e9))
            if effort and abs(effort["stamp_ns"] - stamp_ns) <= 25_000_000:
                row["effort"] = [effort["nm"][i] for i in order]
                row["effort_stamp_ns"] = effort["stamp_ns"]
            samples.append(row)
        previous_stage = row["stage"]
    if not samples:
        raise ValueError(f"No {side} controller samples for {stage!r}")
    last = samples[-1]
    first = last["t"]
    count = 0
    for row in reversed(samples):
        if (abs(row["v_ref"]).max() > .001 or abs(row["v"]).max() > .03
                or abs(row["q_ref"] - last["q_ref"]).max() > .002
                or abs(row["q"] - last["q"]).max() > .004
                or (count and not 0. < first - row["t"] <= .25)):
            break
        first = row["t"]
        count += 1
    return last, count, last["t"] - first


def gravity_at(xml, side, names, measured):
    """Differentiate the potential of the driver's body-to-TCP chain at the encoders."""
    doc = ElementTree.fromstring(xml)
    hw = doc.find(f"ros2_control[@name='openarm_{side}_hardware_interface']/hardware")
    if hw is None or hw.findtext("plugin") != "openarm_hardware/OpenArm_v10HW":
        raise ValueError("Expected the captured lab V10 hardware description")
    config = {item.get("name"): item.text for item in hw.findall("param")}
    model = Model(xml)
    parent = {child: (joint, link) for link, child, joint, *_ in model.chain}
    base, tcp = "openarm_body_link0", f"openarm_{side}_hand_tcp"
    masses = []
    link = tcp
    chain_joints = []
    while link != base:
        inertial = doc.find(f"link[@name='{link}']/inertial")
        if inertial is not None:
            mass = float(inertial.find("mass").get("value"))
            masses.append((link, mass, transform(inertial.find("origin"))[:, 3]))
        joint, link = parent[link]
        if joint in names:
            chain_joints.append(joint)
    if chain_joints[::-1] != names:
        raise ValueError("Unexpected arm joint order in the body-to-TCP chain")
    for part in ("finger_equivalent", "payload"):
        if part == "finger_equivalent" and config["hand"].lower() != "true":
            continue
        mass = max(0., float(config[f"{part}_mass_kg"]))
        com = [float(config[f"{part}_com_{axis}"]) for axis in "xyz"]
        masses.append((tcp, mass, np.array([*com, 1.])))

    pose = dict.fromkeys((joint for _, _, joint, *_ in model.chain), 0.)
    pose.update(zip(names, measured))

    def potential(joint, step):
        frames = model.frames(pose | {joint: pose[joint] + step})
        up = frames[base][:3, 2]
        return 9.81 * sum(mass * (up @ (frames[frame] @ com)[:3]) for frame, mass, com in masses)

    h = 1e-5
    tau = np.array([(potential(j, h) - potential(j, -h)) / (2*h) for j in names])
    return config, tau


def audit(folder, side, stage):
    names = [f"openarm_{side}_joint{i}" for i in range(1, 8)]
    urdf = (folder / "native.urdf").read_bytes()
    trace = folder / "tracking.jsonl"
    with trace.open() as stream:
        row, count, dwell = terminal_sample(stream, side, stage, names)
    config, gravity = gravity_at(urdf, side, names, row["q"])
    scale = float(np.clip(float(config["gravity_compensation_scale"]), 0., 1.))
    limit = max(0., float(config["gravity_torque_limit_nm"]))
    error = row["q_ref"] - row["q"]
    kp = np.array([float(config[f"kp{i}"]) for i in range(1, 8)])
    return dict(stage=stage, side=side, controller_stamp_s=row["t"], final_hold_s=dwell,
                final_hold_samples=count, stationary_hold=dwell >= .25,
                urdf_sha256=hashlib.sha256(urdf).hexdigest(),
                tracking_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
                hardware_plugin="openarm_hardware/OpenArm_v10HW", can_interface=config["can_interface"],
                scale=scale, feedforward_limit_nm=limit, names=names,
                q_ref_rad=row["q_ref"].tolist(), q_rad=row["q"].tolist(), error_rad=error.tolist(),
                model_gravity_nm=gravity.tolist(),
                configured_feedforward_nm=np.clip(scale * gravity, -limit, limit).tolist(),
                estimated_position_term_nm=(kp * error).tolist(), measured_effort_nm=row["effort"],
                measured_effort_stamp_ns=row["effort_stamp_ns"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="directory containing native.urdf and tracking.jsonl")
    parser.add_argument("--side", required=True, choices=("left", "right"))
    parser.add_argument("--stage", required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.run, args.side, args.stage), indent=2, allow_nan=False))
