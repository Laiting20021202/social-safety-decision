"""Split fast evidence from slow SAM and visualization at their actual exposure."""

from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np

from active.hand_pause import Clearance
from hand_stream import SemanticSlot
from hand_watch import segment
from sim3d.hand_motion import cone_hit, forecast
from sim3d.hand_pipeline import live_decision


class AsyncGate:
    def __init__(self, pipeline, detect, projection, folder):
        self.pipeline, self.detect = pipeline, detect
        self.projection, self.folder = projection, folder
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.slot = SemanticSlot()
        self.clear = Clearance(0)
        self.held = True
        self.last_clear = 0
        self.pose = None
        self.veto = folder / "semantic-veto"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.pool.shutdown(wait=True)
        self.slot.close()

    def semantic(self, views, stamp, seq, timed, register):
        try:
            data = {}
            segment(self.pipeline, views, data)
            hand, pouch = np.stack(data["hand"]), data["pouch"]
            blocked = cone_hit(timed, hand, views)
            if blocked:
                self.veto.touch()
            job = self.folder / f"sample-{seq:03d}-semantic.tmp.npz"
            np.savez_compressed(
                job,
                exposure_monotonic_ns=stamp,
                hand=hand,
                pouch=np.stack(pouch) if pouch is not None else np.zeros_like(hand),
            )
            job.replace(self.folder / f"sample-{seq:03d}-semantic.npz")
            estimate = register(pouch, hand) if register and not blocked else None
            return stamp, time.monotonic(), (seq, blocked, estimate)
        except Exception:
            self.veto.touch()
            raise

    def update(self, views, sample, q, timed, seconds, seq, register=None):
        if sample.get("receipt_gap", False):
            # The previous response expired after leaving this process.
            self.held = True
            self.clear.reset()
            self.last_clear = 0
        stamp = int(sample["exposure_monotonic_ns"])
        pair, groups = self.detect(views)
        projection, latch = self.projection.assess(sample, views, q, groups)
        hands = [
            dict(
                box=np.asarray(h["box"]),
                velocity=None if h["velocity"] is None else np.asarray(h["velocity"]),
            )
            for h in pair["hands"]
        ]
        conflict = forecast(
            timed,
            seconds,
            hands,
            observations_old_s=max(0, (time.monotonic_ns() - stamp) / 1e9),
        )
        done, timeout = self.slot.poll()
        if done is not None:
            self.pose = done[2]
            if done[1]:
                self.last_clear = 0
            elif not timeout:
                self.last_clear = self.slot.stamp
        positive = self.veto.exists()
        if positive and done is not None and done[1]:
            self.veto.unlink(missing_ok=True)
        self.accepted = self.slot.submit(
            self.pool, self.semantic, views, stamp, seq, timed, register
        )
        now = time.monotonic_ns()
        age = (now - stamp) / 1e6
        expired = live_decision({"action": "proceed"}, age).get("clock_hold")
        blocked = bool(
            expired
            or timeout
            or positive
            or conflict is not None
            or projection in ("pause", "latched")
        )
        was_held = self.held
        if blocked:
            self.clear.reset()
            self.held = True
        elif self.held:
            # As on the NUC, accumulate distinct fast pairs while stopped.
            # Clearance itself requires two new semantics and checks the last age.
            self.held = not self.clear.update(
                now, (stamp, stamp), self.last_clear, not bool(sample["settled"])
            )
        action = "hold" if self.held else "proceed"
        return dict(
            action=action,
            live_action=action,
            resumed=was_held and not self.held,
            seq=seq,
            tick=int(sample["tick"]),
            loaded=bool(sample["loaded"]),
            native_projection=projection,
            native_stop=latch,
            conflict_s=conflict,
            stereo_landmarks=pair,
            semantic_veto=positive,
            semantic_timeout=timeout,
            semantic_source_seq=None if done is None else done[0],
            last_clear_semantic_ns=self.last_clear,
            exposure_age_ms=age,
            clock_hold=expired,
            fast_boxes=[
                [np.r_[np.min(g, 0), np.max(g, 0)].tolist() for g in groups.get(i, [])]
                for i in range(2)
            ],
        )


class SceneMonitor:
    """Archive only matched keyframes. Geometry cannot renew a motion lease."""

    def __init__(self, folder):
        self.folder = folder
        self.geometry = None
        self.pouch_memory = None
        self.pending = None
        self.pool = ThreadPoolExecutor(max_workers=1)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.pool.shutdown(wait=True)
        if self.geometry is not None:
            self.geometry.close()
        if self.pending:
            self.pending.result()

    def submit(self, views, q, seq, semantic):
        if self.pending:
            if not self.pending.done():
                return
            self.pending.result()
        self.pending = self.pool.submit(self.archive, views, q, seq, semantic)

    def archive(self, views, q, seq, semantic):
        from sim3d.temporal_pair import TemporalPair
        from sim3d.shared_semantics import feature_pixels

        if self.geometry is None:
            self.geometry = TemporalPair()
        frame = self.geometry.infer(views, q, features="hand")
        if not frame["processed"]:
            return
        stem = f"sample-{seq:03d}"
        masks = self.folder / f"{stem}-semantic.npz"
        # Join only this exposure, on the recording thread.
        if semantic.result()[2][0] != seq or not masks.is_file():
            return
        with np.load(masks) as source:
            hand, pouch = source["hand"], source["pouch"]
        from sim3d.shared_semantics import pouch_features
        if hand.any():
            self.pouch_memory = None
        elif pouch.any():
            cloud = pouch_features(frame, pouch, hand)
            if len(cloud) >= 12:
                self.pouch_memory = (int(views[0]["stamp_ns"]), q.copy(), cloud)
        labels = feature_pixels(hand, frame["image_uv"]) == 1
        temp = self.folder / f"{stem}-rgbd.tmp.npz"
        np.savez_compressed(
            temp,
            labels=labels,
            hand=hand,
            pouch=pouch,
            **{
                k: frame[k]
                for k in ("pointmap_base", "point_confidence", "image_uv", "K", "T")
            },
        )
        temp.replace(self.folder / f"{stem}-rgbd.npz")
