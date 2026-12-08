"""Offline Isaac sensor relay to the same pinned temporal worker as the station."""

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "single"), str(ROOT)]
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import station
from active.metric import SelfFilter, World
from active.sweep import RouteSweep
from active.temporal_control import evaluate
from active.vision import CORNERS
from active.worker import grasp_transform
from taught import load_route


@contextmanager
def planner(model):
    cmd = [
        "docker",
        "run",
        "--rm",
        "--init",
        "--network",
        "none",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--user",
        f"0:{os.getgid()}",
        "-i",
        "-v",
        f"{ROOT}:/grasp:ro",
        "-v",
        f"{model}:/model:ro",
        "-w",
        "/grasp",
        "--entrypoint",
        "bash",
        "laiting-openarm-test:humble",
        "-ec",
        "source /root/openarm/environment.sh 189 >/dev/null; export PYTHONPATH=/grasp:$PYTHONPATH; exec python3 -u sim3d/plan_service.py",
    ]
    with subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as p:
        try:
            if p.stdout.readline().strip() != "PLANNER_READY":
                raise RuntimeError("Isolated MoveIt failed to start")

            def request(command):
                p.stdin.write(json.dumps(command, allow_nan=False) + "\n")
                p.stdin.flush()
                line = p.stdout.readline()
                if not line.startswith("CHECKED "):
                    raise RuntimeError("Planning worker disconnected")
                out = json.loads(line[8:])
                if "error" in out:
                    raise ValueError(out["error"])
                return out

            yield request
        finally:
            p.stdin.close()
            try:
                p.wait(timeout=12)
            except subprocess.TimeoutExpired:
                p.terminate()


def control(folder, stream):
    model = folder / "model"
    req = json.loads((model / "request.json").read_text())
    if not wait(folder / "anchor.npz"):
        return
    capture = hashlib.sha256((folder / "anchor.npz").read_bytes()).hexdigest()
    req["overlay_capture_sha256"] = req["capture_sha256"]
    req["capture_sha256"] = capture
    (model / "request.json").write_text(json.dumps(req, allow_nan=False))
    robot = SelfFilter.load(
        (model / "native.urdf").read_text(), os.environ["OPENARM_DESCRIPTION_ROOT"]
    )
    world = None
    camera = None
    integrated = os.environ.get("SIM_SCENE") == "integrated"
    # The inherited three-pouch study monitors Temporal; its observer validates
    # the measured dual-arm geometry in an independent, fixture-only planner.
    with (
        planner(model) as request,
        planner(model) if integrated else nullcontext(None) as observer_request,
    ):
        if integrated:
            observer_paths(folder, observer_request)
        for ref, sample, item, latency in stream:
            begin = time.monotonic()
            if world is None:
                world = World(ref, robot)
                if not np.allclose(
                    req["chest"]["base_from_chest"], ref["base_from_chest"], atol=1e-6
                ):
                    raise ValueError("Mismatched base frame")
                with np.load(folder / "anchor.npz") as anchor:
                    # Surveyed open space in front of the archived study's board.
                    world.register_static(
                        anchor["q"], [[0.10, -0.295, 0.175], [0.29, 0.035, 0.47]]
                    )
                    camera = {"base_from_chest": anchor["pose"], "K": anchor["K"]}
            q, path = sample["q"], sample["path"]
            seq, tick = int(sample["seq"]), int(sample["tick"])
            measured = np.c_[np.tile(q[:7], (len(path), 1)), path]
            loaded = bool(sample["loaded"])
            hand, hand_ms = sample.get("hand", ([], None))
            relations = sample.get("hoi")
            witnesses = []
            if bool(sample.get("observer_request", False)):
                observer_paths(folder, observer_request, sample)
            try:
                bag = grasp_transform(load_route()["packets"][0])
                scene = dict(
                    world.update(item, q, held=bag if loaded else None),
                    capture_sha256=capture,
                )
                (folder / f"world-{seq:03d}.json").write_text(json.dumps(scene))
                hit = None
                if scene["boxes_mm"]:
                    links = robot.links + [
                        (
                            "openarm_left_hand",
                            CORNERS * [0.10, 0.10, 0.08] + [0, 0, 0.035],
                        )
                    ]
                    project = SimpleNamespace(
                        links=links, model=robot.model, lf=q[15], bag=bag
                    )
                    sweep = RouteSweep(project, ref, measured, loaded)
                    hit = sweep.metric_hit(scene["boxes_mm"], q[:15])
                result = evaluate(
                    request,
                    scene,
                    capture,
                    1_000_000_000 + round(tick * 1e9 / 120),
                    q[:15],
                    measured,
                    loaded=loaded,
                )
                if hand:
                    from interaction import hand_evidence
                    from route import JOINTS, LEFT_FINGER, SHELF

                    xyz = []
                    if os.environ.get("SIM_SCENE") == "handoff":
                        links = [
                            (
                                name,
                                (vertices.min(0) + vertices.max(0)) / 2
                                + CORNERS * ((vertices.max(0) - vertices.min(0)) / 2),
                            )
                            for name, vertices in robot.links
                            if name.startswith(
                                (
                                    "openarm_right_link5",
                                    "openarm_right_link6",
                                    "openarm_right_link7",
                                    "openarm_right_hand",
                                    "openarm_right_left_finger",
                                    "openarm_right_right_finger",
                                )
                            )
                        ]
                    else:
                        links = []
                    for pos in measured[:: max(1, len(measured) // 30)]:
                        frames = robot.model.frames(
                            dict(zip((*JOINTS, LEFT_FINGER), [*pos, q[15]]))
                        )
                        base = np.linalg.inv(frames["openarm_body_link0"])
                        tip = base @ frames[SHELF["tip_link"]]
                        for link, vertices in links:
                            pose = base @ frames[link]
                            xyz.extend(vertices @ pose[:3, :3].T + pose[:3, 3])
                        if loaded:
                            world_bag = tip @ bag
                            xyz.extend(
                                CORNERS * [0.020, 0.075, 0.100] @ world_bag[:3, :3].T
                                + world_bag[:3, 3]
                            )
                        xyz.append(tip[:3, 3])
                    witnesses = hand_evidence(hand, camera, scene, xyz)
                    if result["action"] != "hold" and any(
                        x["route_view_overlap"] for x in witnesses
                    ):
                        result = {
                            "action": "hold",
                            "reason": "human hand in the projection of the remaining 3D route",
                        }
                result.update(
                    boxes=len(scene["boxes_mm"]),
                    fixed_count=scene["fixed_count"],
                    sweep=hit,
                    self_points=scene["self_points"],
                    payload_shadow=scene["payload_shadow"],
                    residual_mm=scene["residual_mm"],
                )
            except ValueError as exc:
                result = {"action": "hold", "reason": str(exc)}
            result.update(
                seq=seq,
                loaded=loaded,
                tick=tick,
                inference_ms=item["ms"],
                response_ms=round((latency + time.monotonic() - begin) * 1000, 1),
                hand_boxes=hand,
                hand_witnesses=witnesses,
                hand_ms=hand_ms,
                hoi_links=relations,
            )
            print("CONTROL", json.dumps(result), flush=True)
            tmp = folder / f"sample-{seq:03d}.tmp"
            tmp.write_text(json.dumps(result, allow_nan=False))
            tmp.rename(tmp.with_suffix(".json"))


def observer_paths(folder, request, sample=None):
    from active.vision import candidate_views

    context = {}
    fixed_shelf = sample is None and (folder / "hand-mode.txt").is_file()
    phase = "raised_observer_transit"
    if sample is not None and (folder / "model/sim-fixture.json").is_file():
        from sim3d.observer_scene import observation

        context["sim_observation"] = observation(sample)
        phase = context["sim_observation"]["phase"]
    if sample is None:
        with np.load(folder / "anchor.npz") as data:
            q = data["q"][:15].tolist()
        first = request({"op": "view", "q": q})
        if "path" not in first:
            raise ValueError(f"Left observer blocked {first.get('hold')}")
        nominal = first["path"][-1]
        if fixed_shelf:
            q = [*nominal, *q[7:]]
        paths = [] if fixed_shelf else [first["path"]]
        views = list(candidate_views(nominal, shelf_auto=fixed_shelf))
        candidates = views[:1] if fixed_shelf else views[1:]
        output = folder / "left-views.json"
    else:
        q = sample["q"][:15].tolist()
        nominal = sample["observer_nominal"].tolist()
        paths = []
        repair = phase == "repair_backing"
        candidates = [np.asarray(q[:7])]
        if not repair:
            candidates.extend(candidate_views(nominal, shelf_auto=(folder / "hand-mode.txt").is_file()))
        output = folder / f"left-views-{int(sample['seq']):03d}.json"
        if (
            not repair
            and "observer_target" in sample
            and np.asarray(sample["observer_target"]).shape == (3,)
        ):
            # Reorient the rigid wrist camera toward the current RGB/FK target.
            # Every candidate is solved and collision checked in the worker.
            eye = np.asarray(sample["wrist_pose"])[:3, 3]
            mount = np.asarray(sample["observer_mount"])
            target = np.asarray(sample["observer_target"])
            aimed = []
            for offset in ([0, 0, 0], [0, 0, 0.035], [0, 0.035, 0], [0, -0.035, 0]):
                origin = eye + offset
                z = target - origin
                if np.linalg.norm(z) < 0.10:
                    continue
                z /= np.linalg.norm(z)
                x = np.cross(z, [0, 0, 1])
                if np.linalg.norm(x) < 0.1:
                    continue
                x /= np.linalg.norm(x)
                pose = np.eye(4)
                pose[:3, :3] = np.column_stack([x, np.cross(z, x), z])
                pose[:3, 3] = origin
                try:
                    view = request(
                        {
                            "op": "view_pose",
                            "q": q,
                            "hand_pose": (pose @ np.linalg.inv(mount)).tolist(),
                            "loaded": bool(sample["loaded"]),
                            "phase": phase,
                            **context,
                        }
                    )
                    aimed.append(np.asarray(view["path"][-1]))
                except ValueError:
                    continue
            candidates = (
                aimed
                if bool(sample.get("observer_pointing", False))
                else [candidates[0], *aimed, *candidates[1:]]
            )
    checks = 0
    rejected = []
    keep_current = False
    for goal in candidates:
        try:
            if sample is not None:
                points = np.c_[np.tile(goal, (len(sample["path"]), 1)), sample["path"]]
                state = [*goal, *q[7:]]
                checked = request(
                    {
                        "op": "validate",
                        "q": state,
                        "points": points.tolist(),
                        "loaded": bool(sample["loaded"]),
                        "raised": False,
                        "phase": phase,
                        "observer_candidate_left": not np.allclose(
                            goal, q[:7], atol=1e-6, rtol=0
                        ),
                        **context,
                    }
                )
                checks += checked["checked"]
                if np.max(abs(goal - q[:7])) < 0.010:
                    paths.append([q[:7], q[:7]])
                    if phase == "repair_backing" or not bool(sample["observer_scan"]):
                        keep_current = True
                        break
                    continue
            result = request(
                {
                    "op": "connect",
                    "side": "left",
                    "q": q,
                    "goal": goal.tolist(),
                    "loaded": bool(sample["loaded"]) if sample is not None else False,
                    "phase": phase,
                    **context,
                }
            )
        except ValueError as exc:
            rejected.append(str(exc))
            continue
        if fixed_shelf and result.get("strategy") != "DIRECT":
            rejected.append("Indirect shelf observation")
            continue
        if fixed_shelf:
            paths.append([*first["path"], *result["path"][1:]])
        else:
            paths.append(result["path"])
        if len(paths) == (
            1
            if sample is not None and bool(sample.get("observer_pointing", False))
            else 3
        ):
            break
    result = {
        "nominal": nominal,
        "fixed_shelf": fixed_shelf,
        "paths": paths,
        "right_path_checks": checks,
        "keep_current": keep_current,
        "rejected": rejected,
    }
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(result))
    temp.rename(output)


def jpeg(rgb):
    ok, data = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not ok:
        raise ValueError("Failed to encode simulated RGB")
    return data


def wait(file, *, timeout=120):
    deadline = time.monotonic() + timeout
    while not file.exists():
        if (file.parent / "finished").exists():
            return False
        if time.monotonic() > deadline:
            raise TimeoutError(file)
        time.sleep(0.02)
    return True


def prepare(folder):
    if not wait(folder / "anchor.npz"):
        raise RuntimeError("Missing t0")
    with np.load(folder / "anchor.npz") as t:
        cv2.imwrite(str(folder / "initial.jpg"), t["rgb"][:, :, ::-1])
        pose = json.loads(
            (station.ROOT / "hardware/hand_guided/chest-survey.json").read_text()
        )
        if not np.allclose(t["pose"], pose["base_from_camera"], atol=1e-6):
            raise ValueError("Unregistered simulation camera")
        z = np.rint(t["depth"] * 1000).astype("uint16")
        np.savez(
            folder / "data.npz",
            camera1_stamps=[1_000_000_000],
            previous_ns=900_000_000,
            camera1_K=t["K"],
            camera1_D=np.zeros(5),
            camera1_model="plumb_bob",
            camera1_jpeg=jpeg(t["rgb"]),
            previous=jpeg(t["previous"]),
            camera1_depth=cv2.imencode(".png", z)[1],
        )


def next_display_sample(folder, previous):
    """Return only completed semantic exposures, coalescing any GPU backlog."""
    while True:
        latest = max((int(p.name.split("-")[1]) for kind in ("semantic", "rgbd")
                      for p in folder.glob(f"sample-*-{kind}.npz")), default=0)
        if latest > previous:
            return latest
        if (folder / "finished").exists():
            return None
        time.sleep(.03)


def maps(folder, semantics=None, backend="local", *, latest=False):
    prepare(folder)
    if backend == "thor":
        import thor

        launch = thor.command(folder)
    else:
        launch = nullcontext(
            [*station.gpu_command(folder), "-i", station.IMAGE, "--stream"]
        )
    with (
        launch as cmd,
        subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as gpu,
    ):
        try:
            ref = None
            for line in gpu.stdout:
                if line.startswith(b"TEMPORAL_REFERENCE "):
                    ref = json.loads(line.split(b" ", 1)[1])
                    (folder / "reference.json").write_text(json.dumps(ref))
                elif line.strip() == b"TEMPORAL_READY":
                    break
                else:
                    print(line.decode().strip(), flush=True)
            else:
                raise RuntimeError("Temporal GPU startup failed")
            if ref is None:
                raise ValueError("Missing t0 pointmap")
            seq = 0
            while True:
                seq = next_display_sample(folder, seq) if latest else seq + 1
                if seq is None:
                    return
                name = f"sample-{seq:03d}"
                file = folder / (name + ".npz")
                if not wait(file):
                    return
                with np.load(file) as sample:
                    item = dict(sample)
                stamp = 1_000_000_000 + round(int(item["tick"]) * 1e9 / 120)
                packet = jpeg(item["rgb"]).tobytes()
                start = time.monotonic()
                pending = semantics.submit(item["rgb"], seq) if semantics else None
                gpu.stdin.write(struct.pack("!QI", stamp, len(packet)) + packet)
                gpu.stdin.flush()
                for line in gpu.stdout:
                    if line.startswith(b"TEMPORAL_LIVE "):
                        result = json.loads(line[14:])
                        if result["stamp_ns"] != stamp:
                            raise ValueError("Wrong Temporal sample")
                        tmp = folder / (name + "-map.tmp")
                        tmp.write_text(json.dumps(result))
                        tmp.replace(folder / (name + "-map.json"))
                        if latest:
                            pointer = folder / "last-map.tmp"
                            pointer.write_text(str(seq))
                            pointer.replace(folder / "last-map")
                        if pending is not None:
                            hand, ms, links = pending.result()
                            item.update(hand=(hand, ms), hoi=links)
                        yield ref, item, result, time.monotonic() - start
                        break
                else:
                    raise RuntimeError("Temporal stream terminated")
        finally:
            gpu.stdin.close()
            try:
                gpu.wait(timeout=8)
            except subprocess.TimeoutExpired:
                gpu.terminate()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--record", action="store_true")
    p.add_argument("--latest", action="store_true")
    p.add_argument("--hand", action="store_true")
    p.add_argument("--hoi", type=Path)
    p.add_argument("--backend", choices=("local", "thor"), default="local")
    args = p.parse_args()
    try:
        if args.record:
            for ref, sample, item, latency in maps(args.out, backend=args.backend, latest=args.latest):
                print(
                    f"FRAME {sample['seq']} INFERENCE_MS {item['ms']} ROUNDTRIP_MS {1000 * latency:.1f}",
                    flush=True,
                )
        elif args.hand or args.hoi:
            from interaction import HandDetector, hoi_detr_frame

            reports = None
            digests = None
            if args.hoi:
                archive = json.loads(args.hoi.read_text())
                reports = {r["file_name"]: r for r in archive["images"]}
                digests = json.loads(
                    args.hoi.with_suffix(".rgb-sha256.json").read_text()
                )
            detector = HandDetector(search_all=True) if reports is None else None

            def detect(rgb, seq):
                if reports is None:
                    boxes, ms = detector.detect(rgb)
                    return boxes, ms, None
                row = reports.get(f"sample-{seq:03d}.jpg")
                if row is None:
                    return [], None, None
                if hashlib.sha256(jpeg(rgb).tobytes()).hexdigest() != digests.get(
                    row["file_name"]
                ):
                    raise ValueError("HOI inference belongs to different image bytes")
                hand = hoi_detr_frame(row, width=rgb.shape[1], height=rgb.shape[0])
                boxes = (
                    [d["box"] for d in hand["detections"] if d["role"] == "hand"]
                    if hand
                    else []
                )
                return boxes, None, hand["links"] if hand else None

            with ThreadPoolExecutor(max_workers=1) as pool:
                adapter = SimpleNamespace(submit=lambda *v: pool.submit(detect, *v))
                try:
                    control(args.out, maps(args.out, adapter, backend=args.backend))
                finally:
                    if detector:
                        detector.close()
        else:
            control(args.out, maps(args.out, backend=args.backend))
    except Exception:
        (args.out / ("display-error.txt" if args.latest else "error.txt")).write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
