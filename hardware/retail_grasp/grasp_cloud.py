"""Thor Temporal MASt3R RGB reconstruction for the workstation RViz display."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import os
import subprocess
import threading
import time
from typing import NamedTuple

import cv2
import message_filters
import numpy as np
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage
from scipy.spatial import cKDTree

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
    hand: dict | None = None


def entry_pair(pairs, observations, after, last_surface, now):
    """Prefer the latest unprocessed hand exposure while acquiring the first E box."""
    available = dict(pairs)
    for row in reversed(observations):
        stamps = tuple(row["stamps"])
        if (row["camera_pair_valid"] and row["hand_epoch"] and stamps in available
                and min(stamps) > last_surface and all(t > old for t, old in zip(stamps, after))
                and max(stamps) <= now < min(stamps) + FRESH_NS // 2):
            return available[stamps]
    return None


def interrupted_scene(previous, packet, observations, last_empty):
    """Require two empty E results before replacing an active display with an empty one.

    No interpolation or refresh of the previous scene. The controller processes
    all camera observations independently, including both empty results.
    """
    if not (previous and previous.hand and previous.hand["boxes_m"] and packet and not packet["boxes_m"]):
        return False
    stamp = min(packet["stamps"])
    if not previous.stamp < last_empty < stamp:
        return True
    return any(0 < min(row["stamps"]) - stamp < FRESH_NS and row["camera_pair_valid"]
               and (row["hands"] or row["wrist_boxes"]) for row in observations)


def display_layers(result, pouch=None):
    """Decode the RGB head's surface evidence and two semantic classes."""
    if "surface_ijk" in result:
        from sim3d.hand_voxels import ORIGIN as hand_origin

        scene = np.asarray(ORIGIN) + (result["surface_ijk"] + .5) * VOXEL_M
        values = result["surface_values"]
        rgb = np.rint(255. * values[:, 1:4] / values[:, :1]).clip(0, 255).astype("u1")
        fixed = scene[values[:, 4] == 1]
        if pouch is None:
            pouch = scene[values[:, 4] == 2]
        # Use the actual positive E cells. The extended hand grid has its own origin.
        if len(result["hand_ijk"]):
            palms = hand_origin + (result["hand_ijk"] + .5) * VOXEL_M
            scene = np.vstack((scene, palms))
            rgb = np.vstack((rgb, np.tile(np.array([225, 133, 51], "u1"), (len(palms), 1))))
        return ((scene, rgb), (fixed, None), (pouch, None))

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


def shelf_masks(views, bounds):
    """Match artwork on the very same JPEGs while Thor decodes the pair."""
    corners = np.array(list(product(*bounds.T)))
    masks = []
    for view in views:
        uv, depth = project(corners, view)
        masks.append(None if min(depth) <= .05 else pouch_image(view["jpeg"], uv)[1])
    return masks


def shelf_views(views, result, bounds, *, masks=None):
    """Fuse only artwork-supported returns inside the rear pouch's registered volume."""
    observed = []
    if masks is None:
        masks = shelf_masks(views, bounds)
    for i, mask in enumerate(masks):
        if mask is None:
            continue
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


def displayed_pouch(scene, view, result, mask):
    """Build a box from rendered cells supported by the matched print."""
    empty = scene[:0], []
    if mask is None or not len(scene):
        return empty
    measured, _ = pouch_surface(result, mask)
    if not len(measured):
        return empty
    uv, depth = project(scene, view)
    visible = (depth > .05) & mask_at(mask, uv)
    cells = scene[visible]
    near, _ = cKDTree(measured).query(cells, distance_upper_bound=1.5 * VOXEL_M)
    cells = cells[np.isfinite(near)]
    if len(cells) < 8:
        return empty
    lo, hi = np.percentile(cells, [1, 99], axis=0)
    return cells, [(0, 1, (hi + lo) / 2, hi - lo + VOXEL_M)]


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

    def __init__(self, camera_node, folder, chest, scene, *, fixed=None):
        from active.hand_voxel_gate import checkpoint

        self.fixed = fixed
        self.paired_stamp = 0
        self.pair = self.latest = self.chest_image = None
        self.new_pair = threading.Event()
        self.hand_checkpoint = checkpoint()
        self.hand_watch = self.latest_hand = self.requested_pair = None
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
                                (CameraInfo, f"/camera/{name}{INFO}" if fixed is None
                                 else f"/cod_grasp/input/{name}/camera_info")):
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
            request = json.loads((self.folder / "request.json").read_text())
            if self.fixed is None:
                _, runtime, _ = station.temporal_sources()
                rig = json.loads((runtime / "config/camera-calibration.json").read_text())
                wrist = rig["link_from_optical"][rig["camera_links"].index("openarm_left_hand")]
                calibration = Model((self.folder / "native.urdf").read_text()), rigid(self.chest), rigid(wrist)
                from active.handoff import FixtureProjection

                survey = FixtureProjection(self.folder, request)
            else:
                calibration = self.fixed.calibration
                survey = getattr(self.fixed, "preview_survey", None)
            corners = np.array(list(product(*self.reference.T)))
            seen = pair_seen = (0, 0)
            last_surface = last_empty = 0
            wrist_registration = getattr(self.fixed, "preview_wrist_registration", None)
            used_registration = False
            with (TemporalPair(hand_checkpoint=self.hand_checkpoint) as model,
                  ThreadPoolExecutor(max_workers=1, thread_name_prefix="pouch-print") as pool):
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
                    # Keep temporal state warm even when the wrist looks away from
                    # the shelf. The hand head still needs that paired RGB exposure.
                    parallel = self.hand_watch is not None and not display_only()
                    pair = None
                    if parallel:
                        # The latest camera pair can already be empty after a brief
                        # edge detection. Send the matching original JPEGs instead
                        # of discarding a positive that arrived during the GPU pass.
                        acquiring = not (self.latest and self.latest.hand and self.latest.hand["boxes_m"])
                        for wait in (False, True):
                            if wait:
                                self.new_pair.clear()
                                self.new_pair.wait(.10)
                            if acquiring:
                                pair = entry_pair(self.pairs.copy(), self.hand_watch.voxel_pairs.copy(),
                                                  pair_seen, last_surface, time.time_ns())
                                if pair is not None:
                                    break
                    pair, history = pair or self.pair, self.joints.copy()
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
                            if self.fixed is None:
                                views = [canonical(view(name, rgb, info), eye)
                                         for name, eye, (rgb, info) in zip((CHEST, WRIST), ("chest", "wrist"), pair)]
                            else:
                                views = self.fixed.views(pair)
                                if views is None:
                                    self.paired_stamp = 0
                                    self.status = "CAMERA CALIBRATION CHANGED"
                                    continue
                            use_registration = (wrist_registration is not None and
                                                np.max(abs(joints[1][1][:7] - wrist_registration[0])) <= .035)
                            if use_registration != used_registration:
                                model.reset("preview_wrist_registration_changed")
                                used_registration = use_registration
                            pair_calibration = (*calibration[:2], wrist_registration[1]) if use_registration else calibration
                            q = exposure_pose(views, joints, pair_calibration)
                            uv, z = project(corners, views[1])
                            in_wrist = (z > .05) & np.all((uv >= [0, 0]) & (uv < [640, 360]), axis=1)
                            if parallel or has_hand or np.sum(in_wrist) >= 4:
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
                                profile = "scene_hand" if parallel else "rgbd"
                                self.requested_pair = times if parallel else None
                                preview_mask = getattr(self.fixed, "preview_pouch_mask", None)
                                if preview_mask is None:
                                    pending_masks = pool.submit(shelf_masks, views, self.reference)
                                else:
                                    pending_masks = pool.submit(preview_mask, views[0]["jpeg"])
                                submitted_ns = time.time_ns()
                                result = model.infer(views, q, features=profile, hand_boxes=native_boxes)
                                self.requested_pair = None
                                has_hand = image_boxes is not None
                                if not result["processed"] and result.get("failure"):
                                    self.status = f"RGB PAIR: {result['failure']}"
                                if has_hand:
                                    event = "preview_hand_inference" if display_only() else "hand_inference"
                                    print(json.dumps(dict(event=event, stamps=times,
                                                          finished_ns=time.time_ns(), boxes=image_boxes,
                                                          scene_points=len(result.get("surface_ijk", ())),
                                                          hand_cells=len(result.get("hand_ijk", ())),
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
                                    if parallel and hand_row is None:
                                        # Missing 2D evidence is not a negative observation.
                                        print(json.dumps(dict(event="unmatched_hand_pair", stamps=times)), flush=True)
                                        continue
                                    if self.fixed is not None:
                                        from stereo_check import audit_pair

                                        try:
                                            excluded = [[[v * 2 for v in box] for box in eye]
                                                        for eye in (image_boxes or ((), ()))]
                                            audit = audit_pair(views, result, excluded)
                                            print(json.dumps(dict(event="stereo_metric_audit", **audit)), flush=True)
                                            if not audit["passed"]:
                                                raise ValueError("Held-out stereo pointmap error exceeds 12 mm")
                                        except (ValueError, RuntimeError, cv2.error) as exc:
                                            self.paired_stamp = 0
                                            self.latest_hand = None
                                            self.status = f"UNVERIFIED GEOMETRY: {exc}"
                                            print(json.dumps(dict(event="stereo_metric_rejected", reason=str(exc),
                                                                  stamps_ns=times)), flush=True)
                                            model.reset("independent_stereo_audit_failed")
                                            continue
                                        self.paired_stamp = min(times)
                                    packet = None
                                    if has_hand:
                                        packet = {**result["hand_geometry"], "stamps": times,
                                                  "image_boxes": image_boxes, "hand_epoch": hand_row["hand_epoch"]}
                                        if os.environ.get("OPENARM_GRASP_IO") == "isaac":
                                            from sim3d.hand_voxels import ORIGIN as hand_origin

                                            packet["voxel_centers_m"] = (
                                                hand_origin + (result["hand_ijk"] + .5) * VOXEL_M).round(6).tolist()
                                        self.latest_hand = packet
                                        if packet["boxes_m"] and not display_only():
                                            self.hand_watch.publish()
                                    elif parallel:
                                        packet = {**result["hand_geometry"], "stamps": times,
                                                  "image_boxes": [[], []], "hand_epoch": 0}
                                    if preview_mask is None:
                                        pouch, objects = shelf_views(views, result, self.reference,
                                                                     masks=pending_masks.result())
                                        layers = display_layers(result, pouch)
                                    else:
                                        layers = display_layers(result)
                                        pouch, objects = displayed_pouch(layers[0][0], views[0], result,
                                                                         pending_masks.result())
                                        layers = (*layers[:2], (pouch, None))
                                    hand_supported = bool(packet and packet["boxes_m"])
                                    if min(times) > last_surface and (len(layers[0][0]) >= 32 or hand_supported):
                                        if parallel and interrupted_scene(
                                                self.latest, packet, self.hand_watch.voxel_pairs.copy(),
                                                last_empty):
                                            last_empty = min(times)
                                            print(json.dumps(dict(event="superseded_empty_scene", stamps=times)), flush=True)
                                            self.track(views, result, calibration[0], q)
                                            continue
                                        last_surface = min(times)
                                        self.chest_image = times[0], views[0]["jpeg"]
                                        self.latest = GraspMap(last_surface, layers, objects, self.chest_image,
                                                               "chest+wrist", packet)
                                        self.status = "CHEST + WRIST RGB"
                                        if use_registration:
                                            self.status += " / VIEW ALIGNED"
                                        # Send the scene before the slower held-pouch pose fit.
                                        self.track(views, result, calibration[0], q)
                                        continue
                    # The fixed camera supplies its own current RGB geometry when
                    # the moving camera looks away or misses an exposure.
                    if survey is None or stamps == seen or stamps[1] <= last_surface:
                        continue
                    reading = self.hand_watch.result if self.hand_watch is not None else None
                    if (reading and reading.get("camera_pair_valid")
                            and (reading["hands"] or reading["wrist_boxes"])
                            and 0 <= time.time_ns() - min(reading["stamps"]) < FRESH_NS):
                        # Let the freshly paired hand request use the worker first.
                        continue
                    seen = stamps
                    chest_pair = list(chest_frames)[-2:]
                    if self.fixed is None:
                        frames = [canonical(view(CHEST, rgb, info), "chest") for rgb, info in chest_pair]
                    else:
                        if not all(self.fixed.matches_info(CHEST, info) for _, info in chest_pair):
                            self.status = "CHEST CALIBRATION CHANGED"
                            continue
                        frames = [canonical(view(CHEST, rgb, info, serials=self.fixed.serials), "chest")
                                  for rgb, info in chest_pair]
                    current = frames[-1]
                    if self.fixed is None and not np.allclose(current["K"], request["chest"]["K"], rtol=0, atol=.1):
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
                    fallback_view = {**current, "base_from_optical": calibration[1]}
                    preview_mask = getattr(self.fixed, "preview_pouch_mask", None)
                    if preview_mask is None:
                        pouch, objects = pouch_surface(result, mask, self.reference)
                    else:
                        pouch, objects = displayed_pouch(xyz, fallback_view, result, preview_mask(current["jpeg"]))
                    from grasp_background import exposure_joints
                    self.track([fallback_view], result,
                               calibration[0], exposure_joints(history, stamps[1]))
                    self.chest_image = stamps[1], picture
                    self.latest = GraspMap(stamps[1], ((xyz, colors), (xyz[:0], None), (pouch, None)),
                                           objects, self.chest_image, "chest")
                    anchor_name = "SHELF" if self.fixed is None else "SURVEY"
                    self.status = f"CHEST RGB / {anchors} {anchor_name} LANDMARKS"
                    last_surface = stamps[1]
        except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            self.paired_stamp = 0
            self.status = "INFERENCE UNAVAILABLE"
            print(f"Thor Temporal MASt3R: {exc}", flush=True)

    def close(self):
        self.stop.set()
        self.thread.join()
