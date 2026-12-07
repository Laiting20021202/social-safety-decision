"""Live dual RGB stop-only companion. No controller launch or motion commands."""

import argparse
import json
import signal
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from hand_observe import CAMERAS, HandPipeline, next_rgb, read, source, station


def detect(detector, views):
    for view in views:
        image = cv2.imdecode(np.frombuffer(view["jpeg"], np.uint8), 1)
        if detector.process(
            cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        ).multi_hand_landmarks:
            return "MediaPipe " + view["camera_id"]
    return False


def segment(pipeline, views):
    _, _, masks, _ = pipeline.infer(views)
    if masks is None or len(masks) != 2:
        raise RuntimeError("Incomplete SAM3 hand masks")
    for view, mask in zip(views, masks):
        if mask.any():
            return "SAM3 " + view["camera_id"]
    return False


class Link:
    def __init__(self, sink, run):
        self.sink, self.run = sink, run
        self.lock = threading.Lock()
        self.reason = None

    def send(self, stamps, veto):
        with self.lock:
            if self.reason:
                raise RuntimeError(self.reason)
            row = {
                "run": self.run,
                "serials": list(CAMERAS.values()),
                "stamps": stamps,
                "veto": veto,
            }
            if veto:
                self.reason = veto
                print("HAND_STOP", json.dumps(row), flush=True)
            self.sink.stdin.write(json.dumps(row).encode() + b"\n")
            self.sink.stdin.flush()
            if veto:
                raise RuntimeError(veto)
            age = int(read(self.sink))
            print(json.dumps(dict(row, age_ms=age / 1e6)), flush=True)

    def semantic(self, pipeline, views):
        try:
            veto = segment(pipeline, views)
        except Exception as exc:  # noqa: BLE001 - every worker failure must latch
            veto = f"SAM3 failed: {exc}"
        if veto:
            self.send([v["stamp_ns"] for v in views], veto)
        print("SAM3", views[0]["stamp_ns"], flush=True)


def watch(feed, pipeline, detector, pool, sink, args):
    link = Link(sink, feed.staged)
    _, views, last, *_ = next_rgb(feed, (0, 0))
    # Warm both models before opening a session. An old negative never renews it.
    if hit := detect(detector, views) or segment(pipeline, views):
        raise RuntimeError("Startup hand veto: " + hit)
    pending = None
    submitted = 0.0
    count = 0
    completed = announced = False
    while not args.pairs or count < args.pairs:
        _, views, last, *_ = next_rgb(feed, last)
        hit = detect(detector, views)
        if pending is not None:
            if time.monotonic() - submitted > 2:
                hit = hit or "SAM3 worker timeout"
            elif pending.done():
                pending.result()
                completed = True
                pending = None
        if pending is None and not hit:
            submitted = time.monotonic()
            pending = pool.submit(link.semantic, pipeline, views)
        link.send(last, hit)
        count += 1
        if count >= 5 and not announced and completed:
            announced = True
            print("HAND_WATCH_READY", feed.staged, flush=True)
            if args.ready:
                tmp = args.ready.with_suffix(".tmp")
                tmp.write_text(feed.staged)
                tmp.replace(args.ready)
    if pending:
        pending.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pairs", type=int, choices=range(5, 301), metavar="5..300")
    group.add_argument("--ready", type=Path)
    args = parser.parse_args()
    import mediapipe as mp

    def stop(*_):
        raise SystemExit(1)

    signal.signal(signal.SIGTERM, stop)
    cv2.setNumThreads(1)
    with (
        mp.solutions.hands.Hands(
            static_image_mode=True, max_num_hands=2, min_detection_confidence=0.5
        ) as detector,
        HandPipeline() as pipeline,
        source() as feed,
    ):
        cmd = f"docker exec -i -w {feed.staged} openarm-dev python3 -u active/hand_stop.py relay"
        with (
            subprocess.Popen(
                [*station.SSH, cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE
            ) as sink,
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            try:
                watch(feed, pipeline, detector, pool, sink, args)
            finally:
                sink.stdin.close()
    print("HAND_WATCH_FINISHED", flush=True)


if __name__ == "__main__":
    main()
