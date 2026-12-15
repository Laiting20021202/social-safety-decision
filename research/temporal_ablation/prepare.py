"""Extract paired, timestamped inputs without simulator labels or predicted 3-D boxes."""

import argparse
import bisect
import csv
import hashlib
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CameraInfo, CompressedImage, JointState, PointCloud2

from isaac_hand_evidence import JOINTS, RGB, messages, stamp
from kinematics import Model
from sim3d.temporal_pair import JOINT_NAMES

INFO = tuple(name.split("/image_raw")[0] + "/camera_info" for name in RGB)
CLOUD = "/cod_grasp/cloud"


def visits(root):
    with (root / "正式80輪最終結果/位置保持與接觸逐輪表.csv").open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["eligible_for_observed_rate"] == "True"]
    assert len({r["id"] for r in rows}) == len(rows) == 80
    for r in rows:
        bag = root.joinpath(*Path(r["raw_bag"]).parts[-3:])
        yield (
            int(r["attempt_order"]),
            bag,
            int(r["visitor_entry_ns"]),
            int(r["visitor_exit_ns"] or 0),
        )
    for i, case in enumerate(
        sorted((root / "demo-hand-verification-20261215").glob("demo-*/bag")), 101
    ):
        events = json.loads((case.parent / "metrics.json").read_text())["visitor"]
        yield i, case, events[0]["stamp_ns"], events[-1]["stamp_ns"]


def extract(job):
    folder, (n, bag, enter, leave), dense = job
    target = folder / f"{n:03d}"
    if (target / "inputs.json").exists():
        return
    target.mkdir(exist_ok=True)
    evidence = bag.parent / "evidence"
    meta = json.loads((bag.parent / "metrics.json").read_text())
    direct = next(evidence.glob("direct-grasp-*"))
    chest = json.loads((direct / "request.json").read_text())["chest"]["base_from_chest"]
    rig = json.loads(Path(os.environ["OPENARM_RIG_FILE"]).read_text())
    wrist = np.array(rig["link_from_optical"][rig["camera_links"].index("openarm_left_hand")])
    model = Model((direct / "native.urdf").read_text())
    hands = {}
    with (evidence / "rviz.log").open() as log:
        for line in log:
            if line.startswith("{") and '"event": "hand_inference"' in line:
                row = json.loads(line)
                assert row["profile"] == "scene_hand" and len(set(row["stamps"])) == 1
                hands[row["stamps"][0]] = row["boxes"]
    if leave:
        assert leave > enter
    stop = leave or 2**63 - 1 - 2_000_000_000
    cloud, js, images, cameras = set(), {}, [{}, {}], [{}, {}]
    topics = (*RGB, *INFO, JOINTS, CLOUD)
    for topic, _, payload in messages(
        bag, topics, start=enter - 12_000_000_000, end=stop + 2_000_000_000
    ):
        if topic == JOINTS:
            m = deserialize_message(payload, JointState)
            q = dict(zip(m.name, m.position))
            js[stamp(m)] = [q[k] for k in JOINT_NAMES]
        elif topic == CLOUD:
            cloud.add(stamp(deserialize_message(payload, PointCloud2)))
        elif topic in INFO:
            m = deserialize_message(payload, CameraInfo)
            assert (m.width, m.height) == (640, 360) and not any(m.d)
            cameras[INFO.index(topic)][stamp(m)] = list(m.k)
        else:
            m = deserialize_message(payload, CompressedImage)
            assert "jpeg" in m.format.lower()
            images[RGB.index(topic)][stamp(m)] = bytes(m.data)
    joint_times = sorted(js)
    eligible = sorted(t for t in cloud.union(hands) if t <= stop and t > enter - 11_000_000_000)
    aligned = {}
    for t in eligible:
        if not all(t in cam for cam in (*images, *cameras)) or not joint_times:
            continue
        i = bisect.bisect_left(joint_times, t)
        jt = min(joint_times[max(0, i - 1) : i + 1], key=lambda j: abs(t - j))
        if abs(jt - t) <= 25_000_000:
            aligned[t] = jt
    warm = [t for t in aligned if t < enter][-6:]
    during = [t for t in aligned if t >= enter]
    selected = during
    if not dense and n < 100 and len(during) > 32:
        selected = [during[i] for i in np.linspace(0, len(during) - 1, 32).round().astype(int)]
    assert selected and warm, (n, len(warm), len(selected), len(cloud), len(hands))
    rows = []
    for t in warm + selected:
        jt = aligned[t]
        q = js[jt]
        links = model.frames(dict(zip(JOINT_NAMES, q)))
        pose = np.linalg.solve(links["openarm_body_link0"], links["openarm_left_hand"]) @ wrist
        hashes = []
        for i, cam in enumerate(images):
            (target / f"{t}-{i}.jpg").write_bytes(cam[t])
            hashes.append(hashlib.sha256(cam[t]).hexdigest())
        rows.append(
            dict(
                t=t,
                jt=jt,
                q=q,
                K=[c[t] for c in cameras],
                T=[chest, pose.tolist()],
                sha=hashes,
                boxes=hands.get(t, [[], []]),
                logged=t in hands,
                warm=t < enter,
            )
        )
    info = dict(
        n=n,
        trial=meta["id"],
        side=meta["side"],
        condition=meta["condition"],
        speed=meta["hand_speed_scale"],
        enter=enter,
        leave=leave,
        eligible=sum(t >= enter for t in eligible),
        aligned=len(during),
        frames=rows,
    )
    temp = target / "inputs.tmp"
    temp.write_text(json.dumps(info))
    temp.replace(target / "inputs.json")
    print(
        n,
        info["trial"],
        "aligned",
        len(during),
        "of",
        info["eligible"],
        "selected",
        len(selected),
        "with 2D regions",
        sum(any(r["boxes"]) for r in rows if not r["warm"]),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--only", nargs="+", type=int)
    p.add_argument("--all-updates", action="store_true")
    a = p.parse_args()
    a.folder.mkdir(exist_ok=True, parents=True)
    cases = list(visits(a.root))
    if a.all_updates:
        cases = [v for v in cases if v[0] < 100]
    jobs = [(a.folder, v, a.all_updates) for v in cases if not a.only or v[0] in a.only]
    with Pool(a.workers) as pool:
        list(pool.imap_unordered(extract, jobs))
