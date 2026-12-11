"""Thor Temporal MASt3R RGB reconstruction for the workstation RViz display."""

from collections import deque
from itertools import product
import json
import subprocess
import threading
import time
from typing import NamedTuple

import cv2
import message_filters
import numpy as np
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage

from active.hand_stop import FRESH_NS
from active.vision import CHEST, WRIST
from active.pouch import reference_bounds
from capture import INFO, ns
from geometry import rigid
from kinematics import Model
from route import JOINTS, LEFT_FINGER
from scene import printed_face
from sim3d.dual_world import mask_at, project
from sim3d.stereo import MAX_SKEW_NS
from sim3d.temporal_pair import ORIGIN, VOXEL_M, TemporalPair
import station


class GraspMap(NamedTuple):
    stamp: int
    layers: tuple
    objects: list
    chest: tuple
    source: str


def display_layers(result, pouch=None):
    """Decode the RGB head's surface evidence and two semantic classes."""
    geometry, classes = result["geometry"], result["classes"]
    mask = geometry[0] > 76
    # The model packs RGB multiplied by the surface support in channel zero.
    colors = np.rint(255. * geometry[4:7, mask].T / geometry[0, mask, None]).clip(0, 255).astype("u1")

    def centers(selected):
        return np.asarray(ORIGIN) + (np.argwhere(selected) + .5) * VOXEL_M

    if pouch is None:
        pouch = centers(mask & (classes == 2))
    return ((centers(mask), colors), (centers(mask & (classes == 1)), None), (pouch, None))


def pouch_image(jpeg, shelf_pixels=None):
    """Match the registered package artwork on the chest exposure used by Thor."""
    image = cv2.imdecode(np.frombuffer(jpeg, "u1"), cv2.IMREAD_COLOR)
    mask = np.zeros(image.shape[:2], "u1")
    try:
        search = image
        if shelf_pixels is not None:
            footprint = mask.copy()
            cv2.fillConvexPoly(footprint, cv2.convexHull(np.rint(shelf_pixels).astype("i4")), 1)
            search = cv2.bitwise_and(image, image, mask=cv2.dilate(footprint, np.ones((15, 15), "u1")))
        face, _ = printed_face(search)
    except (ValueError, RuntimeError):
        return image, mask
    corners = np.rint(face).astype("i4")
    cv2.fillConvexPoly(mask, corners, 1)
    cv2.polylines(image, [corners], True, (255, 85, 30), 3, cv2.LINE_AA)
    x, y = corners.min(axis=0)
    cv2.putText(image, "Pouch", (x, max(50, y - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                .65, (255, 85, 30), 2, cv2.LINE_AA)
    return image, mask


def pouch_surface(result, mask, bounds=None):
    """Use only Thor's chest returns at the pixels of this package print."""
    uv = result["image_uv"][0].reshape(-1, 2)
    supported = (result["point_confidence"][0].ravel() > 1.) & mask_at(mask, uv)
    points = result["pointmap_base"][0].reshape(-1, 3)[supported]
    if bounds is not None:
        lo, hi = bounds
        points = points[np.all((points >= lo - VOXEL_M) & (points <= hi + VOXEL_M), axis=1)]
    if len(points) < 8:
        return points[:0], []
    lo, hi = np.percentile(points, [1, 99], axis=0)
    return points, [(0, 1, (hi + lo) / 2, hi - lo + VOXEL_M)]


def shelf_views(views, result, bounds):
    """Fuse only artwork-supported returns inside the rear pouch's registered volume."""
    corners = np.array(list(product(*bounds.T)))
    observed = []
    for i, view in enumerate(views):
        uv, depth = project(corners, view)
        if min(depth) <= .05:
            continue
        _, mask = pouch_image(view["jpeg"], uv)
        per_eye = {k: result[k][i:i+1] for k in ("image_uv", "pointmap_base", "point_confidence")}
        points, _ = pouch_surface(per_eye, mask, bounds)
        if len(points):
            observed.append(points)
    if not observed:
        return np.empty((0,3)), []
    points = np.vstack(observed)
    _, ix = np.unique(np.floor(points / VOXEL_M).astype(int), axis=0, return_index=True)
    lo, hi = np.percentile(points, [1, 99], axis=0)
    return points[ix], [(0, 1, (hi + lo)/2, hi - lo + VOXEL_M)]


def chest_surface(raw, image, k, base, survey):
    """Scale the live Thor pointmap with reobserved fixed shelf features in metres."""
    from rgb_start import scale_check

    h, w = raw.shape
    focal = w / np.tan(np.deg2rad(25.))
    virtual = np.array([[focal, 0., w], [0., focal, h], [0., 0., 1.]])
    world, uv = survey.board_matches(image)
    local = (world - base[:3, 3]) @ base[:3, :3]
    if not len(local):
        raise ValueError("shelf landmarks out of view")
    projected = local @ k.T
    rays = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(k).T
    pixel = np.rint((rays @ virtual.T)[:, :2] / 2).astype(int)
    keep = ((local[:, 2] > .1) & (np.linalg.norm(projected[:, :2]/projected[:, 2:] - uv, axis=1) <= 2.)
            & (pixel >= 0).all(axis=1) & (pixel < [w, h]).all(axis=1))
    samples = np.flatnonzero(keep)
    if len(samples) < 32:
        raise ValueError("insufficient reobserved shelf landmarks")
    # Hold out alternating spatial cells so duplicate SIFT orientations cannot validate themselves.
    _, distinct = np.unique(pixel[samples]//3, axis=0, return_index=True)
    samples = samples[distinct]
    u, v = pixel[samples].T
    depth, expected = raw[v, u], local[samples, 2]
    scale = scale_check(depth, expected, uv[samples])
    z = raw * scale
    v, u = np.nonzero((z > .16) & (z < 1.2))
    rays = np.c_[2*u, 2*v, np.ones(len(u))] @ np.linalg.inv(virtual).T
    xyz = rays*z[v, u, None] @ base[:3, :3].T + base[:3, 3]
    native_uv = (rays @ k.T)[:, :2]
    x, y = np.rint(native_uv).astype(int).T
    inside = ((xyz > ORIGIN) & (xyz < np.asarray(ORIGIN) + VOXEL_M*np.array([48,64,32]))).all(axis=1)
    inside &= (x >= 0) & (x < image.shape[1]) & (y >= 0) & (y < image.shape[0])
    xyz, native_uv = xyz[inside], native_uv[inside]
    colors = image[y[inside], x[inside], ::-1]
    if not len(xyz):
        raise ValueError("no chest points inside workcell")
    _, ids = np.unique(np.floor(xyz/VOXEL_M).astype(int), axis=0, return_index=True)
    return xyz[ids], colors[ids], native_uv[ids], len(samples)


class VisibleHands:
    """Track only current, uniquely triangulated landmarks in the RViz base frame."""

    def __init__(self):
        self.last = (0, 0)
        self.previous = {}
        self.next_id = 1

    def update(self, row, chest, now):
        from hand_relation import associate
        from sim3d.hand_motion import MAX_SPEED, STEP_M
        from sim3d.stereo import RAW_HW, StereoError

        stamps = tuple(row["stamps"])
        dt = (min(stamps) - min(self.last)) * 1e-9
        ordered = all(t > old for t, old in zip(stamps, self.last))
        self.last = stamps
        wrist = row.get("wrist_view")
        shapes = (row["hand_shapes"], row["wrist_shapes"])
        current = []
        if (ordered and chest and all(shapes) and wrist and len(wrist["candidates"]) == 1
                and max(stamps) <= now < min(stamps) + FRESH_NS and max(stamps)-min(stamps) <= 40_000_000
                and tuple(chest["size"]) == tuple(wrist["size"]) == RAW_HW):
            views = [dict(K=chest["K"], base_from_optical=chest["base_from_chest"]),
                     dict(K=wrist["K"], base_from_optical=wrist["candidates"][0])]
            boxes = {i: [2 * np.asarray(shape[:21]) for shape in hands] for i, hands in enumerate(shapes)}
            try:
                current, _ = associate(views, boxes)
            except (ValueError, StereoError):
                pass
        centers = [hand["box"].mean(axis=0) for hand in current]
        ids = list(self.previous)
        assigned = {}
        if centers and ids and 0 < dt <= FRESH_NS * 1e-9:
            distances = np.linalg.norm(np.asarray(centers)[:, None] - list(self.previous.values()), axis=2)
            for i, row_dist in enumerate(distances):
                j = int(row_dist.argmin())
                near = row_dist[j] + 2 * STEP_M
                if (row_dist[j] <= MAX_SPEED * dt and sum(row_dist < near) == 1
                        and sum(distances[:, j] < near) == 1):
                    assigned[i] = ids[j]
        self.previous = {}
        objects = []
        for i, (center, hand) in enumerate(zip(centers, current)):
            if i not in assigned:
                assigned[i] = self.next_id
                self.next_id += 1
            track = assigned[i]
            self.previous[track] = center
            objects.append((1, track, center, np.ptp(hand["box"], axis=0)))
        return objects


class GraspCloud:
    """Keep only the latest paired exposures. The worker has no ROS control interface."""

    def __init__(self, camera_node, folder, chest, scene):
        from active.hand_voxel_gate import checkpoint

        self.pair = self.latest = self.chest_image = None
        self.new_pair = threading.Event()
        self.hand_checkpoint = checkpoint()
        self.hand_watch = self.latest_hand = self.last_localized_hand = None
        self.pairs = deque(maxlen=32)
        self.chest_frames = deque(maxlen=5)
        self.tracker = None
        self.joints = deque(maxlen=256)
        self.status = "STARTING THOR"
        self.stop = threading.Event()
        self.folder, self.chest = folder, chest
        self.reference = reference_bounds(scene)
        sources = []
        for name in (CHEST, WRIST):
            for kind, topic in ((CompressedImage, f"/cod_grasp/input/{name}"),
                                (CameraInfo, f"/camera/{name}{INFO}")):
                sources.append(message_filters.Subscriber(camera_node, kind, topic, qos_profile=qos_profile_sensor_data))
        self.sync = message_filters.ApproximateTimeSynchronizer(sources, 20, MAX_SKEW_NS / 1e9)
        self.sync.registerCallback(self.receive)
        self.chest_sync = message_filters.ApproximateTimeSynchronizer(sources[:2], 12, .025)
        self.chest_sync.registerCallback(lambda image, info: self.chest_frames.append((image, info)))
        self.thread = threading.Thread(target=self.run, name="thor-grasp-cloud", daemon=True)
        self.thread.start()

    def track(self, views, result, model, q):
        tracker = self.tracker
        if tracker is None or tracker.command is None:
            return
        tip = None
        if q is not None:
            from route import SHELF
            frames = model.frames(dict(zip((*JOINTS, LEFT_FINGER), q)))
            tip = np.linalg.solve(frames["openarm_body_link0"], frames[SHELF["tip_link"]])
        tracker.update(views, result, tip)

    def receive(self, chest, chest_info, wrist, wrist_info):
        if max(abs(ns(chest) - ns(chest_info)), abs(ns(wrist) - ns(wrist_info))) <= 25_000_000:
            self.pair = ((chest, chest_info), (wrist, wrist_info))
            if self.hand_checkpoint:
                self.pairs.append((tuple(map(ns, (chest, wrist))), self.pair))
                self.new_pair.set()

    def hand_regions(self, stamps):
        """Wait only for the exact RGB detections, never borrow another pair."""
        deadline = time.monotonic() + .28
        while not self.stop.is_set():
            for row in reversed(self.hand_watch.voxel_pairs.copy()):
                if tuple(row["stamps"]) == stamps:
                    return row
            if time.monotonic() >= deadline:
                return None
            self.stop.wait(.003)

    def feedback(self, stamp, values):
        self.joints.append((stamp, [values[n] for n in (*JOINTS, LEFT_FINGER)]))

    def run(self):
        while not self.stop.is_set():
            self.stream()
            self.stop.wait(2)

    def stream(self):
        from hand_camera_source import view
        from hand_observe import canonical, exposure_pose
        from active.hand_voxel_gate import display_only

        try:
            _, runtime, _ = station.temporal_sources()
            rig = json.loads((runtime / "config/camera-calibration.json").read_text())
            wrist = rig["link_from_optical"][rig["camera_links"].index("openarm_left_hand")]
            calibration = Model((self.folder / "native.urdf").read_text()), rigid(self.chest), rigid(wrist)
            from active.handoff import FixtureProjection

            request = json.loads((self.folder / "request.json").read_text())
            survey = FixtureProjection(self.folder, request)
            corners = np.array(list(product(*self.reference.T)))
            seen = pair_seen = (0, 0)
            last_surface = 0
            with TemporalPair(hand_checkpoint=self.hand_checkpoint) as model:
                print(f"Thor Temporal MASt3R ready, RGB head {model.model['head_sha256']}", flush=True)
                print(json.dumps(dict(event="temporal_runtime", **model.model)), flush=True)
                while not self.stop.wait(.015):
                    chest_frames = self.chest_frames.copy()
                    if len(chest_frames) < 2 or time.time_ns() - ns(chest_frames[-1][0]) > 650_000_000:
                        self.status = "WAITING FOR CHEST RGB"
                        continue
                    stamps = tuple(ns(rgb) for rgb, _ in list(chest_frames)[-2:])
                    if not 0 < stamps[1] - stamps[0] <= 1_000_000_000:
                        continue
                    reading = self.hand_watch.result if self.hand_watch is not None else None
                    parallel = bool(reading and reading.get("hand_epoch") and not display_only())
                    if parallel:
                        # Avoid starting a long decode on the previous queued frame.
                        self.new_pair.clear()
                        self.new_pair.wait(.10)
                    pair, history = self.pair, self.joints.copy()
                    if pair and history:
                        hand_row = None
                        if self.hand_watch is not None and not parallel:
                            matched = dict(self.pairs.copy())
                            for row in reversed(self.hand_watch.voxel_pairs.copy()):
                                key = tuple(row["stamps"])
                                if key > pair_seen and key in matched:
                                    pair, hand_row = matched[key], row
                                    break
                            else:
                                # Don't consume a camera pair before its own 2D result arrives.
                                pair = None
                    if pair and history:
                        times = tuple(ns(rgb) for rgb, _ in pair)
                        joints = [min(history, key=lambda row: abs(row[0]-t)) for t in times]
                        has_hand = parallel or bool(hand_row and (hand_row["hands"] or hand_row["wrist_boxes"]))
                        usable = ((min(times) > last_surface or has_hand)
                                  and time.time_ns()-min(times) < 350_000_000
                                  and all(t > old for t, old in zip(times, pair_seen))
                                  and all(abs(t-q[0]) <= 25_000_000 for t, q in zip(times, joints)))
                        if usable:
                            views = [canonical(view(name, rgb, info), eye)
                                     for name, eye, (rgb, info) in zip((CHEST, WRIST), ("chest", "wrist"), pair)]
                            q = exposure_pose(views, joints, calibration)
                            uv, z = project(corners, views[1])
                            in_wrist = (z > .05) & np.all((uv >= [0, 0]) & (uv < [640, 360]), axis=1)
                            if has_hand or np.sum(in_wrist) >= 4:
                                if pair_seen[0] and min(times)-min(pair_seen) > 1_000_000_000:
                                    model.reset("stereo_resumed")
                                pair_seen = times
                                image_boxes = None
                                def regions():
                                    nonlocal image_boxes, hand_row
                                    if parallel:
                                        hand_row = self.hand_regions(times)
                                    if not hand_row or not hand_row["hand_epoch"]:
                                        return [[], []]
                                    image_boxes = [hand_row[k] for k in ("hands", "wrist_boxes")]
                                    return [[[value*2 for value in box] for box in eye] for eye in image_boxes]

                                native_boxes = (regions if parallel else regions()) if has_hand else None
                                profile = ("hand_box" if has_hand and 0 < min(times)-last_surface < 750_000_000
                                           else "rgbd")
                                submitted_ns = time.time_ns()
                                result = model.infer(views, q, features=profile, hand_boxes=native_boxes)
                                has_hand = image_boxes is not None
                                if has_hand:
                                    event = "preview_hand_inference" if display_only() else "hand_inference"
                                    print(json.dumps(dict(event=event, stamps=times,
                                                          finished_ns=time.time_ns(), boxes=image_boxes,
                                                          memory_reused=result["sequence"]["memory_reused"],
                                                          hand_head_sha256=model.model["hand_head_sha256"],
                                                          rgb_head_sha256=model.model["head_sha256"],
                                                          parallel=parallel,
                                                          **result.get("hand_geometry", {}),
                                                          failure=result.get("failure"),
                                                          metric_scale=result.get("metric_scale"),
                                                          profile=profile,
                                                          submitted_ns=submitted_ns,
                                                          inference_ms=result.get("inference_ms"),
                                                          elapsed_ms=result["elapsed_ms"])), flush=True)
                                if result["processed"]:
                                    if has_hand:
                                        self.latest_hand = {**result["hand_geometry"], "stamps": times,
                                                            "image_boxes": image_boxes,
                                                            "hand_epoch": hand_row["hand_epoch"],
                                                            "chest_shapes": hand_row["hand_shapes"],
                                                            "chest_K": views[0]["K"].tolist(),
                                                            "base_from_chest": views[0]["base_from_optical"].tolist()}
                                        if self.latest_hand["boxes_m"]:
                                            self.last_localized_hand = self.latest_hand
                                            if not display_only():
                                                self.hand_watch.publish()
                                    if profile == "hand_box":
                                        continue
                                    pouch, objects = shelf_views(views, result, self.reference)
                                    layers = display_layers(result, pouch)
                                    if min(times) > last_surface and len(layers[0][0]) >= 32:
                                        last_surface = min(times)
                                        self.track(views, result, calibration[0], q)
                                        self.chest_image = times[0], views[0]["jpeg"]
                                        self.latest = GraspMap(last_surface, layers, objects, self.chest_image, "chest+wrist")
                                        self.status = "CHEST + WRIST RGB"
                                        continue
                    # The fixed camera supplies its own current RGB geometry when
                    # the moving camera looks away or misses an exposure.
                    if stamps == seen or stamps[1] <= last_surface:
                        continue
                    reading = self.hand_watch.result if self.hand_watch is not None else None
                    if (reading and reading.get("camera_pair_valid")
                            and (reading["hands"] or reading["wrist_boxes"])
                            and 0 < stamps[1] - last_surface < 750_000_000):
                        # Let the freshly paired hand request use the worker first.
                        continue
                    seen = stamps
                    frames = [canonical(view(CHEST, rgb, info), "chest") for rgb, info in list(chest_frames)[-2:]]
                    current = frames[-1]
                    if not np.allclose(current["K"], request["chest"]["K"], rtol=0, atol=.1):
                        self.status = "CHEST CALIBRATION CHANGED"
                        continue
                    raw = model.chest_depth(*frames)
                    picture = cv2.imdecode(np.frombuffer(current["jpeg"], "u1"), 1)
                    try:
                        xyz, colors, uv, anchors = chest_surface(raw, picture, current["K"], calibration[1], survey)
                    except ValueError as exc:
                        self.status = "CHEST: " + str(exc)
                        continue
                    pixels, _ = project(corners, {**current, "base_from_optical": calibration[1]})
                    _, mask = pouch_image(current["jpeg"], pixels)
                    result = dict(image_uv=uv[None], pointmap_base=xyz[None],
                                  point_confidence=np.full((1, len(xyz)), 2.))
                    pouch, objects = pouch_surface(result, mask, self.reference)
                    from grasp_background import exposure_joints
                    self.track([{**current, "base_from_optical": calibration[1]}], result,
                               calibration[0], exposure_joints(history, stamps[1]))
                    self.chest_image = stamps[1], picture
                    self.latest = GraspMap(stamps[1], ((xyz, colors), (xyz[:0], None), (pouch, None)),
                                           objects, self.chest_image, "chest")
                    self.status = f"CHEST RGB / {anchors} SHELF LANDMARKS"
                    last_surface = stamps[1]
        except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            self.status = "INFERENCE UNAVAILABLE"
            print(f"Thor Temporal MASt3R: {exc}", flush=True)

    def close(self):
        self.stop.set()
        self.thread.join()
