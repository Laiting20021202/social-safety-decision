"""Replay the validated 230 trajectory with Isaac Sim 4.5 and encode the seven-stage video."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import trimesh
from overlay import compose
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from plan import Robot, curve, require

# The cuts and quantitative captions correspond to precisely this trajectory.
PLAN_SHA = "f39a8a7e4f8b2ea5edb8335a2ca7ec7a5f2f217e08d889dc7ea24a0805e8d1ec"
MOVIE = "OpenArm_cod_soft_Isaac.mp4"
W, H, FPS = 1440, 810, 30


def geometry(site, work):
    arrays, desc, cache = {}, {}, {}
    for link in ET.parse(site / "native.urdf").findall("link"):
        visual = link.find("visual")
        name = link.attrib["name"]
        if visual is None or "aruco" in name:
            continue
        mesh = visual.find("geometry/mesh")
        xyz = np.fromstring(visual.find("origin").attrib["xyz"], sep=" ")
        scale = np.fromstring(mesh.attrib["scale"], sep=" ")
        path = (
            site
            / "description"
            / mesh.attrib["filename"].split("openarm_description/")[1]
        )
        if path not in cache:
            scene = trimesh.load(path, force="scene", process=False)
            cache[path] = [
                part for part in scene.dump() if isinstance(part, trimesh.Trimesh)
            ]
        desc[name] = []
        for i, part in enumerate(cache[path]):
            key = f"{name}x{i}"
            faces = part.faces[:, ::-1] if np.prod(scale) < 0 else part.faces
            arrays[key + "v"] = (part.vertices * scale + xyz).astype("f")
            arrays[key + "f"] = faces.astype("i")
            arrays[key + "n"] = (part.vertex_normals * np.sign(scale)).astype("f")
            material = getattr(part.visual, "material", part.visual)
            desc[name].append([key, int(material.main_color[0])])
    (work / "meshes.json").write_text(json.dumps(desc))
    np.savez(work / "meshes.npz", **arrays)
    shutil.copyfile(site / "mount.json", work / "mount.json")
    return list(desc)


def matrices(pose):
    transforms = np.tile(np.eye(4), (len(pose), 1, 1))
    transforms[:, :3, :3] = Rotation.from_quat(pose[:, 3:]).as_matrix()
    transforms[:, :3, 3] = pose[:, :3]
    return transforms


def prepare(seven, source, trace, work):
    raw = source.read_bytes()
    require(
        hashlib.sha256(raw).hexdigest() == PLAN_SHA,
        "Expected the original p9 trajectory",
    )
    plan = json.loads(raw)
    robot = Robot(seven)
    events = plan["events"]
    times = np.arange(0, events["end"], 1 / FPS)
    with np.load(trace, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        require(
            meta["input_sha256"] == PLAN_SHA
            and meta["seed"] == int(data["seed"]) == 230,
            "Wrong trace or seed",
        )
        require(
            meta["hz"] == 480
            and np.allclose(
                data["t"],
                np.arange(round(events["end"] * 480) + 1) / 480,
                rtol=0,
                atol=1e-9,
            ),
            "Incomplete physics clock",
        )
        indices = np.rint(times * 480).astype(int)
        poses = {
            name: data[name][indices] for name in ("ps", "Rs", "tcp", "pad0", "pad1")
        }
    require(all(np.isfinite(v).all() for v in poses.values()), "Non-finite trace")
    tcp = poses["tcp"]
    jaw = (
        np.linalg.norm(poses["pad0"][:, :3] - poses["pad1"][:, :3], axis=1) / 2 - 0.0008
    )
    require(np.all((jaw >= 0) & (jaw <= 0.04)), "Unexpected gripper position")
    for name in ("tcp", "pad0", "pad1"):
        poses[name] = matrices(poses[name])
    (work / "plan.json").write_bytes(raw)
    names = geometry(seven / "site", work)
    links = {name: robot.model.getFrameId(name) for name in names}
    poses.update({name: [] for name in names})
    segs = plan["segments"]
    curves = [curve(s["knots"]) for s in segs]
    starts = np.array([0, events["lift"], events["retreat"]])
    orientations = Rotation.from_quat(tcp[:, 3:])
    for i, t in enumerate(times):
        j = np.searchsorted(starts, t, side="right") - 1
        q = curves[j](np.clip(t - starts[j], 0, segs[j]["duration"]))
        point, rot = robot.pose(q, jaw[i], segs[j]["left"])
        require(
            np.linalg.norm(point - tcp[i, :3]) < 0.0001
            and (rot * orientations[i].inv()).magnitude() < 0.001,
            "Trace TCP differs from joint trajectory",
        )
        for name, fid in links.items():
            poses[name].append(robot.data.oMf[fid].homogeneous.copy())
    np.savez(work / "poses.npz", t=times, **poses)
    return plan, times


def encode(work, plan, times):
    raw = work / "frames.rgb"
    require(raw.stat().st_size == len(times) * W * H * 3, "Incomplete RTX frame stream")
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-framerate",
        str(FPS),
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-threads",
        "6",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-metadata",
        "title=OpenArm  |  鱈魚香絲右手側抓  ·  Isaac Sim 4.5",
        "-metadata",
        "comment=PhysX contact replay with joint trajectory visualization. No hardware.",
        str(work / MOVIE),
    ]
    with (
        raw.open("rb") as frames,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder,
    ):
        for t in times:
            frame = np.frombuffer(frames.read(W * H * 3), dtype=np.uint8).reshape(
                H, W, 3
            )
            encoder.stdin.write(compose(frame, t, plan).tobytes())
    require(encoder.returncode == 0, "FFmpeg failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("seven", "plan", "trace", "output_dir"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    isaac = (
        Path(os.environ.get("ISAAC_SIM_DIR", Path.home() / "isaacsim")) / "python.sh"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir.resolve() / MOVIE
    with TemporaryDirectory(dir=out.parent) as folder:
        work = Path(folder)
        plan, times = prepare(args.seven, args.plan, args.trace, work)
        subprocess.run(
            [isaac, HERE / "render.py", work],
            check=True,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        encode(work, plan, times)
        (work / MOVIE).replace(out)
    print(f"{len(times)} frames at {FPS} fps → {out}")


if __name__ == "__main__":
    main()
