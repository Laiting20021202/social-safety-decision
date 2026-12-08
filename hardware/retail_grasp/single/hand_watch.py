"""Live dual RGB stop-only companion. No controller launch or motion commands."""

import argparse
import json
import signal
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import semantic_display as display
from hand_observe import CAMERAS, HandPipeline, next_rgb, read, source, station
from hand_tracks import Tracks, components
from rgb_matches import RGBMatcher


def crop_hands(lite, rgb):
    """Return full-image pixel coordinates, including hands cut off by a crop."""
    h, w = rgb.shape[:2]
    windows = [(0, w)] + ([(w - h, w), (0, h)] if w > h else [])
    for x0, x1 in windows:
        result = lite.process(np.ascontiguousarray(rgb[:, x0:x1]))
        for hand in result.multi_hand_landmarks or ():
            yield [(x0 + p.x * (x1 - x0), p.y * h) for p in hand.landmark]


def detect(detector, views, boxes=None):
    hit = False
    for i, view in enumerate(views):
        image = cv2.imdecode(np.frombuffer(view["jpeg"], np.uint8), 1)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        k = (view["stamp_ns"] // 100_000_000) % 3
        for rotation in (0, (1, 3, 2)[k]):
            hands = detector.process(
                np.ascontiguousarray(np.rot90(rgb, rotation))
            ).multi_hand_landmarks
            if not hands:
                continue
            if boxes is not None:
                boxes[i] = []
                for hand in hands:
                    points = []
                    for p in hand.landmark:
                        x, y = (
                            (p.x, p.y),
                            (1 - p.y, p.x),
                            (1 - p.x, 1 - p.y),
                            (p.y, 1 - p.x),
                        )[rotation]
                        points.append((x * w, y * h))
                    boxes[i].append(points)
            hit = "MediaPipe " + view["camera_id"]
            break
    return hit


def wrist_regions(view, tracks):
    if not tracks:
        return []
    sample = view.get("joint_sample")
    if sample is None:
        raise RuntimeError("Wrist hand without exposure-matched feedback")
    return [[view["stamp_ns"], sample, [t["rect"] for t in tracks]]]


def detect_crops(lite, view):
    image = cv2.imdecode(np.frombuffer(view["jpeg"], np.uint8), 1)
    return list(crop_hands(lite, cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))


def dual_detect(detectors, views, boxes, pool):
    # Separate static-image graphs. Both exposures must finish before any ACK.
    crops = []
    if isinstance(detectors[0], tuple):
        detectors, lite = zip(*detectors, strict=True)
        crops = [pool.submit(detect_crops, d, v) for d, v in zip(lite, views, strict=True)]
    wrist_boxes = {}
    wrist = pool.submit(detect, detectors[1], [views[1]], wrist_boxes)
    chest = detect(detectors[0], [views[0]], boxes)
    wrist_hit = wrist.result()
    if 0 in wrist_boxes:
        boxes[1] = wrist_boxes[0]
    hit = wrist_hit or chest
    for i, job in enumerate(crops):
        points = job.result()
        if points:
            boxes.setdefault(i, []).extend(points)
            hit = "MediaPipe " + views[i]["camera_id"]
    return hit


def segment(pipeline, views, result=None):
    q = views[0].get("temporal_q")
    geometry, response, masks, pouch = pipeline.infer(views, q)
    if result is not None:
        result.update(hand=masks, pouch=pouch)
        if q is not None:
            from hand_geometry import evidence
            result["geometry"] = evidence(pipeline.policy, views, geometry, masks)
    if masks is None or len(masks) != 2:
        reasons = [v.get("failure") for v in response["views"]]
        raise RuntimeError(f"Incomplete SAM3 hand masks: {reasons}")
    for view, mask in zip(views, masks):
        if mask.any():
            return "SAM3 " + view["camera_id"]
    return False


class Link:
    def __init__(self, sink, run, folder=None):
        self.folder = folder
        self.latest = None
        self.geometry = None
        self.visual = display.VisualTracks()
        self.visible_ids = [[Tracks(), Tracks()] for _ in range(2)]
        self.sink, self.run = sink, run
        self.lock = threading.Lock()
        self.reason = None
        self.tracks = [[Tracks(), Tracks()] for _ in range(2)]

    def send(
        self, stamps, veto, sam_stamp=0, *, hands=None, wrist=None, semantic_only=False
    ):
        with self.lock:
            if self.reason:
                raise RuntimeError(self.reason)
            row = {
                "run": self.run,
                "serials": list(CAMERAS.values()),
                "stamps": stamps,
                "veto": veto,
                "sam_stamp": sam_stamp,
                "hands": hands or [],
                "wrist": wrist or [],
                "semantic_only": semantic_only,
                "hand3d": self.geometry,
            }
            if veto:
                self.reason = veto
                print("HAND_STOP", json.dumps(row), flush=True)
            self.sink.stdin.write(json.dumps(row).encode() + b"\n")
            self.sink.stdin.flush()
            if veto:
                raise RuntimeError(veto)
            ack = json.loads(read(self.sink))
            if "error" in ack:
                raise RuntimeError("NUC hand stop: " + ack["error"])
            print(json.dumps({**row, **ack}), flush=True)
            if ack.get("streak") == 1 and ack["prior_age_ms"] is not None:
                print("HAND_WARMUP_RETRY", ack["prior_age_ms"], flush=True)
            return ack["ready"] is True

    def show(self, views, boxes):
        if self.folder is None:
            return
        pouch, hand = self.visual.update(views, boxes, self.latest)
        ids = [
            [
                self.visible_ids[i][j].update(v["stamp_ns"], components(group[i]))
                for j, group in enumerate((pouch, hand))
            ]
            for i, v in enumerate(views)
        ]
        display.save(
            self.folder, views, hand=hand, pouch=pouch, tracks=ids, live=True,
            preview=isinstance(self, Preview),
        )
        if any(mask.any() for mask in hand):
            print(
                "HAND_VISIBLE",
                views[0]["stamp_ns"],
                [int(m.sum()) for m in hand],
                flush=True,
            )

    def semantic(self, pipeline, views):
        started = time.monotonic()
        inferred = None
        result = {}
        try:
            veto = segment(pipeline, views, result)
            inferred = time.monotonic()
            geometry = result.pop("geometry", None)
            if geometry is not None:
                print("TEMPORAL_HAND", json.dumps(geometry, allow_nan=False), flush=True)
            horizon = time.monotonic() - views[0]["arrival"] + 1.15
            tracks = [
                [
                    self.tracks[i][j].update(
                        view["stamp_ns"],
                        components(result[name][i]) if result[name] is not None else [],
                        horizon=horizon if j == 1 else 0,
                    )
                    for j, name in enumerate(("pouch", "hand"))
                ]
                for i, view in enumerate(views)
            ]
            result["tracks"] = tracks
            if tracks[0][1] or tracks[1][1]:
                self.send(
                    [v["stamp_ns"] for v in views],
                    False,
                    hands=[t["rect"] for t in tracks[0][1]],
                    wrist=[]
                    if isinstance(self, Preview)
                    else wrist_regions(views[1], tracks[1][1]),
                    semantic_only=True,
                )
                veto = False
        except Exception as exc:  # noqa: BLE001 - every worker failure must latch
            veto = f"SAM3 failed: {exc}"
        try:
            if veto:
                self.send([v["stamp_ns"] for v in views], veto)
        finally:
            if result.get("hand") is not None and any(m.any() for m in result["hand"]):
                display.save(self.folder, views, hand=result["hand"], event=True)
            # The optional SIFT display fallback must never occupy the veto worker.
            if isinstance(self, Preview) and result.get("pouch") is not None:
                from scene import printed_face

                masks = np.asarray(result["pouch"]).copy()
                for i, v in enumerate(views):
                    if masks[i].any():
                        continue
                    try:
                        image = cv2.imdecode(np.frombuffer(v["jpeg"], "u1"), 1)
                        poly, _ = printed_face(image)
                        mask = np.zeros(image.shape[:2], "u1")
                        cv2.fillConvexPoly(mask, np.rint(poly).astype("i4"), 1)
                        masks[i] = mask
                    except (ValueError, RuntimeError, cv2.error):
                        pass
                result["pouch"] = masks
            self.latest = views, result
            display.save(self.folder, views, **result)
        print(
            "SAM3",
            views[0]["stamp_ns"],
            "hand_px",
            (
                []
                if result.get("hand") is None
                else [int(m.sum()) for m in result["hand"]]
            ),
            "temporal_fits",
            self.visual.accepted,
            "infer_ms", None if inferred is None else round(1000 * (inferred - started), 1),
            "worker_ms", round(1000 * (time.monotonic() - started), 1),
            flush=True,
        )
        return views[0]["stamp_ns"], time.monotonic(), geometry


class Preview(Link):
    """Read-only preview. No NUC hand-state writer or actuator connection."""

    def send(self, stamps, veto, sam_stamp=0, **_):
        if veto:
            print("PREVIEW_ONLY", stamps, veto, flush=True)
        return False


def watch(feed, pipeline, detector, pool, sink, args):
    folder = args.ready.parent if args.ready else args.preview
    link = (Preview if args.preview else Link)(sink, feed.staged, folder)
    link.visual.matcher = getattr(args, "matcher", None)
    calibration = None
    if getattr(args, "mount", None):
        from hand_geometry import qualify
        from hand_relation import Relations
        def detect_pair(pair):
            found = {}
            dual_detect(detector, pair, found, pool)
            return found

        calibration = qualify(pipeline, args.mount, folder, detect_pair=detect_pair)
        relations = Relations()
    _, views, last, _, received, _ = next_rgb(feed, (0, 0))
    views[0]["arrival"] = received / 1e9
    # Warm both models before opening a session. An old negative never renews it.
    boxes, result = {}, {}
    if not args.preview and (
        hit := dual_detect(detector, views, boxes, pool) or segment(pipeline, views, result)
    ):
        display.save(folder, views, fast=boxes, **result)
        raise RuntimeError("Startup hand veto: " + hit)
    recorder = None
    if args.ready and (folder / "survey-rgb").is_file():
        from raised_rgb import Recorder

        recorder = Recorder(folder)
    pending = None
    submitted = 0.0
    count = 0
    fast_track = [Tracks(), Tracks()]
    sam_stamp = 0
    drawing = None
    announced = False
    # Overlap one new capture with CPU detection and the relay round trip.
    capture = pool.submit(next_rgb, feed, last)
    while (
        not args.pairs
        or count < args.pairs
        or (not announced and count < args.pairs + 20)
    ):
        raw, views, last, _, received, _ = capture.result()
        if recorder is not None:
            recorder.offer(raw)
        if raw.get("joints"):
            views[1]["joint_sample"] = raw["joints"][1]
        views[0]["arrival"] = received / 1e9
        if not args.pairs or count + 1 < args.pairs or not announced:
            capture = pool.submit(next_rgb, feed, last)
        boxes = {}
        hit = dual_detect(detector, views, boxes, pool)
        predicted = []
        for i in (0, 1):
            fast = []
            for points in boxes.get(i, ()):
                fast.append(np.r_[np.min(points, axis=0), np.max(points, axis=0)])
            predicted.append(fast_track[i].update(last[i], fast, horizon=1.15))
        wrist = []
        if predicted[0] or predicted[1]:
            try:
                if not args.preview:
                    wrist = wrist_regions(views[1], predicted[1])
                hit = False
            except RuntimeError as exc:
                hit = str(exc)
        if pending is not None:
            finished = time.monotonic()
            if pending.done():
                sam_stamp, finished, _ = pending.result()
                pending = None
            if finished - submitted > 2:
                print("SAM3_TIMEOUT_MS", round((finished - submitted) * 1000, 1), flush=True)
                hit = hit or "SAM3 worker timeout"
        if calibration is not None:
            from hand_observe import exposure_pose
            # A background result cannot replace this pair or renew its time.
            link.geometry = None
            if raw.get("joints") is not None:
                exposure_pose(views, raw["joints"], calibration)
                link.geometry = relations.update(views, boxes)
            else:
                relations = Relations()
        keyframe = pending is None and (not hit or args.preview)
        if keyframe:
            submitted = time.monotonic()
            pending = pool.submit(link.semantic, pipeline, views)
        ready = link.send(
            last,
            hit,
            sam_stamp,
            hands=[track["rect"] for track in predicted[0]],
            wrist=wrist,
        )
        # Only the optional overlay may skip frames. Never queue old renders.
        if folder is not None and (drawing is None or drawing.done()):
            if drawing is not None:
                drawing.result()
            drawing = pool.submit(link.show, views, boxes)
        count += 1
        if ready and not announced:
            announced = True
            print("HAND_WATCH_READY", feed.staged, flush=True)
            if args.ready:
                tmp = args.ready.with_suffix(".tmp")
                tmp.write_text(feed.staged)
                tmp.replace(args.ready)
    if pending:
        pending.result()
    if drawing is not None:
        drawing.result()
    if not announced:
        raise RuntimeError("Hand warmup incomplete. Check more pairs before motion.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pairs", type=int, choices=range(5, 301), metavar="5..300")
    group.add_argument("--ready", type=Path)
    group.add_argument("--preview", type=Path)
    parser.add_argument("--any-hand", action="store_true")
    parser.add_argument("--mount", type=Path)
    args = parser.parse_args()
    if args.mount and (not args.ready or args.any_hand):
        parser.error("--mount requires the active --ready session")
    if args.any_hand and not args.ready:
        parser.error("--any-hand requires --ready")
    import mediapipe as mp

    def stop(*_):
        raise SystemExit(1)

    signal.signal(signal.SIGTERM, stop)
    cv2.setNumThreads(1)
    with (
        mp.solutions.hands.Hands(
            static_image_mode=True, max_num_hands=2, min_detection_confidence=0.5
        ) as chest,
        mp.solutions.hands.Hands(
            static_image_mode=True, max_num_hands=2, min_detection_confidence=0.5
        ) as wrist,
        mp.solutions.hands.Hands(
            static_image_mode=True, model_complexity=0, max_num_hands=3
        ) as chest_lite,
        mp.solutions.hands.Hands(
            static_image_mode=True, model_complexity=0, max_num_hands=3
        ) as wrist_lite,
        HandPipeline() as pipeline,
        source() as feed,
        # The active viewer already runs the full Temporal pointmap. Avoid a
        # second display-only GPU encoder competing with dual-camera SAM3.
        RGBMatcher() if args.preview and not (args.preview / "hand-display").exists()
        else nullcontext() as matcher,
    ):
        detectors = ((chest, chest_lite), (wrist, wrist_lite))
        args.matcher = matcher
        if args.preview:
            with ThreadPoolExecutor(max_workers=6) as pool:
                watch(feed, pipeline, detectors, pool, None, args)
            return
        mode = "relay-any" if args.any_hand else "relay"
        cmd = f"docker exec -i -w {feed.staged} openarm-dev python3 -u active/hand_stop.py {mode}"
        with (
            subprocess.Popen(
                [*station.SSH, cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE
            ) as sink,
            ThreadPoolExecutor(max_workers=6) as pool,
        ):
            try:
                watch(feed, pipeline, detectors, pool, sink, args)
            finally:
                sink.stdin.close()
    print("HAND_WATCH_FINISHED", flush=True)


if __name__ == "__main__":
    main()
