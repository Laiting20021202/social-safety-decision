"""Read unmodified rosbag splits and render the five-pane, 1x X9 recording."""

import argparse
from bisect import bisect_right
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CompressedImage, JointState
from std_msgs.msg import Bool, String
from visualization_msgs.msg import MarkerArray
from yaml import safe_load


EYES = ("camera1", "fixed_left")
RGB = tuple(f"/camera/{eye}/color/image_raw/compressed" for eye in EYES)
DETECTIONS = "/cod_grasp/detections"
EXPERIMENT = "/cod_grasp/experiment"
JOINTS = "/joint_states"
HAND_STOP = "/cod_grasp/hand_stop"
RVIZ_STATUS = "/cod_grasp/status"


def metadata(bag):
    return safe_load((bag / "metadata.yaml").read_text())["rosbag2_bagfile_information"]


def decode_split(original, decoded, expected_messages):
    with decoded.open("wb") as output:
        result = subprocess.run(["zstd", "-qdc", str(original)], stdout=output, stderr=subprocess.PIPE)
    if result.returncode == 0:
        return
    # A recorder may leave the zstd trailer unfinished even when the complete
    # SQLite payload is present. Keep the original compressed file untouched.
    if expected_messages is not None and b"premature end" in result.stderr:
        with decoded.open("rb") as output:
            header = output.read(100)
        if header.startswith(b"SQLite format 3\0"):
            page_size = int.from_bytes(header[16:18], "big")
            pages = int.from_bytes(header[28:32], "big")
            if page_size == 1:
                page_size = 65536
            if decoded.stat().st_size == pages * page_size:
                try:
                    with closing(sqlite3.connect(f"{decoded.resolve().as_uri()}?mode=ro", uri=True)) as db:
                        sound = (db.execute("PRAGMA quick_check").fetchall() == [("ok",)]
                                 and db.execute("SELECT COUNT(*) FROM messages").fetchone() == (expected_messages,))
                except sqlite3.Error:
                    sound = False
                if sound:
                    print(f"Verified complete SQLite payload despite the zstd trailer in {original}", file=sys.stderr)
                    return
    raise ValueError(f"Invalid rosbag split {original}: {result.stderr.decode(errors='replace').strip()}")


def messages(bag, topics, *, start=0, end=2**63-1):
    info = metadata(bag)
    files = info["relative_file_paths"]
    with TemporaryDirectory(prefix="openarm-bag-") as scratch:
        decoded = Path(scratch) / "split.db3"
        marks = ",".join("?" for _ in topics)
        for index, file in enumerate(files):
            details = info.get("files", [])
            split = details[index] if len(details) == len(files) else {}
            if split:
                start_ns = split["starting_time"]["nanoseconds_since_epoch"]
                if start_ns + split["duration"]["nanoseconds"] < start or start_ns > end:
                    continue
            original = bag / file
            db = original
            if file.endswith(".zstd"):
                decode_split(original, decoded, split.get("message_count"))
                db = decoded
            with closing(sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)) as connection:
                yield from connection.execute(
                    f"SELECT t.name,m.timestamp,m.data FROM messages m JOIN topics t ON t.id=m.topic_id "
                    f"WHERE t.name IN ({marks}) AND m.timestamp BETWEEN ? AND ? ORDER BY m.timestamp",
                    (*topics, start, end))


def stamp(message):
    return message.header.stamp.sec*1_000_000_000 + message.header.stamp.nanosec


def json_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]


def draw_rgb_hands(image, boxes):
    height, width = image.shape[:2]
    for x, y, w, h in boxes:
        lo = (round(x*width/320), round(y*height/180))
        hi = (round((x+w)*width/320), round((y+h)*height/180))
        cv2.rectangle(image, lo, hi, (42, 80, 235), 2)


def read_experiment(bag):
    trace, detections, joint, stopped, lights = [], [], [], [], []
    for topic, received, data in messages(bag, (EXPERIMENT, DETECTIONS, JOINTS, HAND_STOP, RVIZ_STATUS)):
        if topic == JOINTS:
            msg = deserialize_message(data, JointState)
            values = [v for n, v in zip(msg.name, msg.velocity) if n.startswith("openarm_") and "finger" not in n]
            if len(values) == 14:
                joint.append((stamp(msg), max(abs(v) for v in values)))
        elif topic == HAND_STOP:
            stopped.append((received, deserialize_message(data, Bool).data))
        elif topic == RVIZ_STATUS:
            msg = deserialize_message(data, MarkerArray)
            lamp = next((marker for marker in msg.markers if marker.id == 2), None)
            if lamp is not None:
                lights.append((received, lamp.color.g > .7 and lamp.color.r < .3))
        else:
            row = json.loads(deserialize_message(data, String).data)
            row["received_ns"] = received
            (trace if topic == EXPERIMENT else detections).append(row)
    return trace, detections, joint, stopped, lights


def green_motion_at(times, joint, stopped, lights):
    joint_time = [t for t, _ in joint]
    stopped_time = [t for t, _ in stopped]
    lights_time = [t for t, _ in lights]
    moving = {}
    for t in times:
        ji = bisect_right(joint_time, t)-1
        si = bisect_right(stopped_time, t)-1
        li = bisect_right(lights_time, t)-1
        if (min(ji, si, li) >= 0 and not stopped[si][1] and lights[li][1]
                and t-joint[ji][0] < 100_000_000 and joint[ji][1] > .03):
            moving[t] = joint[ji][1]
    return moving


def rgb_only_checks(rows, moving):
    counts = {eye: dict(positive_frames=0, green_with_motion=0, example=None) for eye in EYES}
    for row in rows:
        chest, wrist = bool(row.get("hands")), bool(row.get("wrist_boxes"))
        if chest == wrist or row.get("hand_voxels") or not row.get("camera_pair_valid"):
            continue
        eye = EYES[0 if chest else 1]
        t = row["received_ns"]
        counts[eye]["positive_frames"] += 1
        if t in moving:
            counts[eye]["green_with_motion"] += 1
            if counts[eye]["example"] is None:
                counts[eye]["example"] = dict(received_ns=t, measured_speed_rad_s=moving[t])
    return counts


def stopped_at(feedback, commanded, cleared, maximum=.03, settle_ns=100_000_000):
    first = previous = None
    for t, speed in feedback:
        if not commanded <= t < cleared:
            continue
        if speed > maximum:
            first = previous = None
            continue
        if previous is None or t-previous > 45_000_000:
            first = t
        previous = t
        if t-first >= settle_ns:
            return first
    return None


def hand_overlap(detections, hand, triangles):
    import trimesh

    pitch = .0125
    results = []
    seen = set()
    for detection in detections:
        packet = detection.get("hand_voxels")
        if not packet:
            continue
        t = min(packet["stamps"])
        if t in seen or t not in hand:
            continue
        seen.add(t)
        mesh = trimesh.Trimesh(vertices=hand[t]["hand_vertices_m"], faces=triangles)
        # Close the wrist cut using its boundary loop. The fingers keep the authored surface.
        edges = mesh.edges_sorted[np.bincount(mesh.edges_unique_inverse)[mesh.edges_unique_inverse] == 1]
        if len(edges):
            boundaries = trimesh.graph.connected_components(edges, min_len=3)
            vertices = mesh.vertices.tolist()
            faces = mesh.faces.tolist()
            for boundary in boundaries:
                pairs = edges[np.isin(edges[:, 0], boundary)]
                if len(pairs) != len(boundary):
                    continue
                base = len(vertices)
                vertices.append(mesh.vertices[boundary].mean(axis=0).tolist())
                faces.extend([int(a), int(b), base] for a, b in pairs)
            mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
        if not mesh.is_watertight:
            continue
        cells = np.unique(np.rint(mesh.voxelized(pitch).fill().points/pitch).astype(int), axis=0)
        boxes = np.asarray(packet["boxes_m"]).reshape(-1, 2, 3)
        for index, (lo, hi) in enumerate(boxes):
            first, last = np.ceil(lo/pitch).astype(int), np.floor(hi/pitch).astype(int)
            predicted = int(np.maximum(0, last-first+1).prod())
            overlap = int(((cells >= first) & (cells <= last)).all(axis=1).sum())
            if predicted:
                results.append(dict(exposure_ns=t, box_index=index, volume_iou=overlap/(len(cells)+predicted-overlap),
                                    hand_coverage=overlap/len(cells)))
    return results


def pouch_geometry(detections, physics):
    observed = {}
    for row in detections:
        track = row.get("tracked_pouch")
        if track and track.get("state") == "observed":
            observed[track["stamp_ns"]] = track
    times = [row["stamp_ns"] for row in physics]
    results = []
    for t, track in observed.items():
        if not times:
            break
        i = bisect_right(times, t)
        choices = range(max(0, i-1), min(i+1, len(times)))
        reference = physics[min(choices, key=lambda n: abs(times[n]-t))]
        if abs(reference["stamp_ns"]-t) > 65_000_000 or not reference.get("pouch_surface_m"):
            continue
        transform = np.asarray(track["base_from_pouch"])
        size = np.asarray(track["size_m"])
        vertices = np.asarray(reference["pouch_surface_m"])
        points = (vertices-transform[:3, 3]) @ transform[:3, :3]
        lo, hi = points.min(axis=0), points.max(axis=0)
        results.append(dict(exposure_ns=t, phase=track["phase"],
                            reference_offset_ms=(reference["stamp_ns"]-t)/1e6,
                            center_error_mm=float(np.linalg.norm((lo+hi)/2)*1000),
                            undercoverage_mm=(1000*np.maximum(np.maximum(-lo, hi)-size/2, 0.)).tolist(),
                            extra_extent_mm=(1000*np.maximum((size-hi+lo)/2, 0.)).tolist()))
    return results


def summarize(bag, evidence):
    trace, detections, joint, stopped, lights = read_experiment(bag)
    plant = next(evidence.glob("isaac-grasp-*"))
    rows = json_lines(plant / "preview-exposures.jsonl")
    hand = {r["stamp_ns"]: r for r in rows if r.get("hand_vertices_m")}
    visible = next((t for t, r in hand.items() if max(v or 0 for v in r["visible_pixels"]) >= 3), None)
    device_events = json_lines(plant / "isaac.log")
    visit = [r for r in device_events if r.get("event") in ("visitor_enter", "visitor_exit")]
    physics = json_lines(plant / "physics.jsonl")
    t0 = visit[0]["stamp_ns"] if visit else None
    t1 = visit[-1]["stamp_ns"] if len(visit) > 1 else 2**63-1
    observed = [row for row in detections if t0 is not None and t0 <= row["received_ns"] < t1]
    positive = next((row for row in observed if row.get("hands") or row.get("wrist_boxes")), None)
    cameras = {eye: sum(bool(row.get(key)) for row in observed)
               for eye, key in zip(EYES, ("hands", "wrist_boxes"))}
    both_eye_sources = {tuple(packet["stamps"]) for row in observed
                        if (packet := row.get("hand_voxels"))
                        and all(packet.get("image_boxes", [[], []]))}
    checked = [e for e in trace if e["event"] == "hand_sweep" and e.get("fresh")
               and t0 is not None and t0 <= e["stamp_ns"] < t1 and e.get("route_id")]
    command = next((e for e in trace if e["event"] == "stop" and e["stopped"]
                    and t0 is not None and t0 <= e["stamp_ns"] < t1), None)
    cleared = next((e["stamp_ns"] for e in trace if e["event"] == "stop" and not e["stopped"]
                    and command and e["stamp_ns"] > command["stamp_ns"]), 2**63-1)
    settled = stopped_at(joint, command["stamp_ns"], cleared) if command else None
    closest = None
    if settled is not None and hand:
        frame = hand[min(hand, key=lambda t: abs(t-settled))]
        if abs(frame["stamp_ns"]-settled) <= 100_000_000:
            import trimesh

            mesh = trimesh.Trimesh(vertices=frame["hand_vertices_m"],
                                   faces=np.load(plant / "hand-triangles.npy"), process=False)
            _, distance, _ = trimesh.proximity.closest_point_naive(mesh, frame["fingertip_m"])
            closest = dict(distance_mm=float(min(distance)*1000),
                           exposure_offset_ms=(frame["stamp_ns"]-settled)/1e6)
    contact = set()
    first_contact = None
    for row in physics:
        found = {tuple(pair) for pair in row["contacts"]
                 if any("Shopper" in p or "VisitorHand" in p for p in pair)
                 and any("Pouch" in p or "/OpenArm/" in p for p in pair)}
        if found and first_contact is None:
            first_contact = row["stamp_ns"]
        contact.update(found)
    hit = next((e for e in checked if e["hit"]), None)
    clear = next((e for e in checked if not e["hit"]), None)
    detected = positive["received_ns"] if positive else None
    decided = min((e.get("decision_ns", e["stamp_ns"]) for e in (hit, clear) if e), default=None)
    status = json.loads((evidence / "run.json").read_text())
    carry_profile = next((e for e in reversed(trace) if e["event"] == "arm_profile"
                          and e["phase"].rsplit("/", 1)[-1] == "carry_to_shelf"
                          and t0 is not None and e["stamp_ns"] < t0), None)
    arm_timing = None
    if carry_profile is not None:
        speeds = [velocity for t, velocity in joint if carry_profile["stamp_ns"] <= t <= t0]
        arm_timing = dict(arm_speed_scale=carry_profile["arm_speed_scale"],
                          velocity_limit_rad_s=carry_profile["velocity_limit_rad_s"],
                          planned_duration_s=carry_profile["planned_duration_s"],
                          trigger_elapsed_s=(t0 - carry_profile["stamp_ns"])/1e9,
                          actual_joint_samples=len(speeds),
                          actual_peak_rad_s=max(speeds, default=None),
                          actual_p95_rad_s=float(np.percentile(speeds, 95)) if speeds else None)
    speed_verified = bool(status.get("arm_speed_scale", 1.) == 1. or (
        arm_timing and arm_timing["arm_speed_scale"] == status["arm_speed_scale"]
        and arm_timing["actual_joint_samples"] and arm_timing["actual_peak_rad_s"] > .03))
    delay = lambda first, next_: (next_-first)/1e6 if first is not None and next_ is not None else None
    hand_approach = None
    if visit and (target := next((r for r in device_events if r.get("event") == "visitor_reach_target"), None)):
        entered = visit[0]
        elapsed = (target["step"]-entered["step"])/entered["physics_hz"]
        displacement = np.linalg.norm(np.asarray(target["hand_center_m"])-entered["hand_center_m"])
        hand_approach = dict(
            physics_steps=target["step"]-entered["step"], simulation_s=elapsed,
            wall_s=(target["stamp_ns"]-entered["stamp_ns"])/1e9,
            mean_net_speed_m_s=float(displacement/elapsed) if elapsed > 0 else None,
            timing_verified=bool(entered["hand_speed_scale"] == status["hand_speed_scale"]
                                 and entered["planned_approach_s"] <= elapsed
                                 <= entered["planned_approach_s"] + 1/entered["physics_hz"]
                                 and displacement > 0.),
        )
    decision = command.get("decision") if command else None
    geometric_stop = bool(command and command["fresh_3d"] and decision is not None and
                          decision["hit"] is not None and decision["route_id"] == command["route_id"] and
                          any(e["hit"] == decision["hit"] and e["source_ns"] == decision["source_ns"]
                              and e["route_id"] == decision["route_id"]
                              and e["decision_ns"] == decision["decision_ns"] <= command["stamp_ns"]
                              for e in checked))
    app_events = json_lines(evidence / "app.log")
    carry_complete = any(e.get("event") == "stage" and e.get("name") == "seat_on_shelf"
                         and t0 is not None and e["time"]*1e9 > t0 for e in app_events)
    gap_holds = [e for e in app_events if e.get("event") == "hand_image_gap_hold"
                 and t0 is not None and t0 <= e["time"]*1e9 <= t1]
    clear_times = [row["stamp_ns"] for row in checked if not row["hit"]]
    moving = green_motion_at(clear_times + [row["received_ns"] for row in detections], joint, stopped, lights)
    clear_moving = [t for t in clear_times if t in moving]
    triangles = plant / "hand-triangles.npy"
    overlap = hand_overlap(detections, hand, np.load(triangles)) if hand and triangles.exists() else []
    localized = {r["exposure_ns"] for r in overlap if r["volume_iou"] > 0}
    localized_moving_clear = [r for r in checked if not r["hit"] and r["stamp_ns"] in moving
                              and min(r["source_ns"]) in localized]
    both_eye_clear = [r for r in localized_moving_clear if tuple(r["source_ns"]) in both_eye_sources]
    outcome = None
    if visit and not status["missing_topics"]:
        outcome = (geometric_stop and settled is not None and not contact if status["condition"] == "inside"
                   else bool(localized_moving_clear and not command and not gap_holds and carry_complete and not contact))
        if "hand_speed_scale" in status:
            outcome = outcome and bool(hand_approach and hand_approach["timing_verified"]) and speed_verified
    return dict(**status, visitor=visit, hand_approach=hand_approach, arm_timing=arm_timing,
                arm_speed_verified=speed_verified, first_visible_ns=visible,
                first_detection_ns=detected, first_fresh_check_ns=decided, first_hit=hit, first_clear=clear,
                first_stop_command=command, settled_ns=settled, mesh_to_fingertip=closest, contacts=sorted(contact),
                first_visitor_contact_sample_ns=first_contact,
                mesh_overlap=overlap, pouch_geometry=pouch_geometry(detections, physics),
                exclusive_2d=rgb_only_checks(detections, moving),
                clear_3d_green_with_motion=len(clear_moving),
                localized_3d_green_with_motion=len(localized_moving_clear),
                localized_clear_example=next(iter(both_eye_clear or localized_moving_clear), None),
                rgb_positive_packets_during_visit=cameras, dual_rgb_localized_clear=len(both_eye_clear),
                first_moving_clear_ns=clear_moving[0] if clear_moving else None,
                image_gap_holds=gap_holds, geometric_stop=geometric_stop, carry_complete=carry_complete,
                latency_ms=dict(visible_to_detection=delay(visible, detected),
                                detection_to_fresh_check=delay(detected, decided),
                                f_check_to_stop=delay(decision["decision_ns"], command["stamp_ns"])
                                if geometric_stop else None,
                                stop_to_settle=delay(command["stamp_ns"], settled) if command else None),
                valid_3d_checks=len(checked), endpoint_passed=outcome)


def video(bag, evidence, destination):
    plant = next(evidence.glob("isaac-grasp-*"))
    app = json_lines(evidence / "app.log")
    settings = json.loads((evidence / "condition.json").read_text())
    start = next(e["time"] for e in app if e["event"] == "stage" and e["name"] == "grasp") - .7
    complete = next(e["time"] for e in app if e["event"] == "cycle_complete" and e.get("returned_to_rest"))
    began = evidence / "rviz-start-ns.txt"
    base = int(began.read_text())/1e9 if began.is_file() else json.loads(
        (evidence / "recording.json").read_text())[0]["began"]
    source = cv2.VideoCapture(str(evidence / "rviz.mp4"))
    view_sizes = re.findall(r"OpenArm shoulder viewport (\d+)x(\d+)", (evidence / "rviz.log").read_text())
    if not view_sizes:
        raise ValueError("Missing the recorded RViz shoulder viewport dimensions")
    view_width, view_height = map(int, view_sizes[-1])
    crop_h = round(view_width*9/16)
    crop_y = 72 + round((view_height-crop_h)/2)
    crop_x = 378
    rviz_fps = source.get(cv2.CAP_PROP_FPS)
    end = min(complete + .4, base + source.get(cv2.CAP_PROP_FRAME_COUNT)/rviz_fps - .02)
    if start < base or end < complete:
        raise ValueError("RViz capture does not cover grasp through return")
    frames = {topic: {} for topic in RGB}
    rectangles = {topic: {} for topic in RGB}
    for topic, _, data in messages(bag, (*RGB, DETECTIONS)):
        if topic in RGB:
            msg = deserialize_message(data, CompressedImage)
            if start-1 <= stamp(msg)/1e9 <= end+1:
                frames[topic][stamp(msg)] = bytes(msg.data)
        else:
            row = json.loads(deserialize_message(data, String).data)
            for eye, t, boxes in zip(RGB, row.get("stamps") or [],
                                     (row.get("hands"), row.get("wrist_boxes"))):
                if t and boxes:
                    rectangles[eye][t] = boxes
    keys = {topic: sorted(frames[topic]) for topic in RGB}
    shots = [sorted((int(p.stem.rsplit("-", 1)[-1]), p) for p in (plant / label).glob("*.jpg"))
             for label in ("shoulder", "overview")]
    if not all([*keys.values(), *shots]):
        raise ValueError(f"Missing camera frames for the five-pane recording. "
                         f"Chest and wrist counts {[len(keys[k]) for k in RGB]}, "
                         f"shoulder and aisle counts {[len(shot) for shot in shots]}")
    shot_times = [[t for t, _ in stream] for stream in shots]
    events = [e for e in app if e["event"] in ("stage", "grasp_test_hand_stop", "cycle_complete")]
    stage = "Grip the pouch"
    paused = False
    command = ["ffmpeg", "-n", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "bgr24",
               "-video_size", "1920x1080", "-framerate", "10", "-i", "-", "-an", "-c:v", "libx264",
               "-preset", "veryfast", "-threads", "2", "-crf", "19", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(destination)]
    fps = 10
    total = int((end-start)*fps)
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        i = k = -1
        current = None
        for j in range(total):
            t = start+j/fps
            ns = int(t*1e9)
            while k+1 < len(events) and events[k+1]["time"] <= t:
                k += 1
                event = events[k]
                if event["event"] == "grasp_test_hand_stop":
                    paused = event["stopped"]
                else:
                    stage = {"carry_to_shelf": "Carry to the shelf",
                             "natural_rest": "Return both arms to rest"}.get(
                        event.get("name"), event.get("name", "Cycle complete").replace("_", " ").capitalize())
            while i < int((t-base)*rviz_fps):
                ok, current = source.read()
                if not ok:
                    raise RuntimeError("RViz recording ended mid-cycle")
                i += 1
            screen = np.full((1080, 1920, 3), (249, 249, 244), dtype=np.uint8)

            def label(value, x, y, size=.85, color=(64, 45, 18)):
                cv2.putText(screen, value, (x, y), cv2.FONT_HERSHEY_DUPLEX, size, color, 2, cv2.LINE_AA)

            def panel(image, x, y, width, height):
                if image is None:
                    raise ValueError(f"Missing image at {t}")
                screen[y:y+height, x:x+width] = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)

            label("OpenArm", 20, 39, 1.05, (99, 108, 0))
            label(stage, 234, 39, .95)
            label("STOP" if paused else "COMPLETE" if t >= complete else "RUNNING", 1170, 39,
                  .85, (37, 45, 180) if paused else (90, 111, 0))
            label("1x PLAYBACK", 1458, 39, .65)
            label(f"T+{t-start:06.1f} s", 1685, 39, .65)
            cv2.line(screen, (20, 61), (20+int(1880*j/total), 61), (90, 111, 0), 3)
            label("Robot view / Left shoulder", 20, 99)
            label("RViz / Thor point cloud", 970, 99)
            for x, title, color in ((1450, "Hand / E 3D", (60, 55, 220)),
                                    (1615, "Pouch", (116, 122, 0)),
                                    (1738, "Shelf stock", (165, 105, 50))):
                cv2.rectangle(screen, (x, 86), (x+12, 98), color, 2)
                label(title, x+20, 99, .51)
            for stream, times, window in zip(shots, shot_times, [(20, 112, 932, 524), (20, 684, 615, 346)]):
                image = stream[max(0, bisect_right(times, ns)-1)][1]
                panel(cv2.imread(str(image)), *window)
            viewport = current[crop_y:crop_y+crop_h, crop_x:crop_x+view_width]
            panel(viewport, 970, 112, 932, 524)
            label("Store aisle", 20, 672)
            for eye, name, x in zip(RGB, ("Chest RGB", "Left wrist RGB"), (651, 1287)):
                label(name, x, 672)
                frame_ns = keys[eye][max(0, bisect_right(keys[eye], ns)-1)]
                image = cv2.imdecode(np.frombuffer(frames[eye][frame_ns], dtype=np.uint8), cv2.IMREAD_COLOR)
                draw_rgb_hands(image, rectangles[eye].get(frame_ns, []))
                panel(image, x, 684, 615, 346)
            label("Isaac Sim 4.5 / OpenArm V10 / Live ROS 2 recording", 20, 1064, .62)
            if speed := settings.get("hand_speed_scale"):
                label(f"Visitor approach {speed:g}x", 930, 1064, .62)
            if arm_scale := settings.get("arm_speed_scale"):
                label(f"OpenArm transit {arm_scale:g}x", 1260, 1064, .62)
            label("Temporal MASt3R", 1685, 1064, .62)
            encoder.stdin.write(screen.tobytes())
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("Video encoding failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--video", type=Path)
    args = parser.parse_args()
    if args.video is not None:
        video(args.bag, args.evidence, args.video)
    else:
        print(json.dumps(summarize(args.bag, args.evidence), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
