"""Apply shelf-auto's native projection veto to exposure-aligned Isaac routes."""

from types import SimpleNamespace

import numpy as np

from active.hand_stop import Guard, HandStop
from active.sweep import RouteSweep
from active.vision import CORNERS
from hand_tracks import Tracks


class NativeProjection:
    def __init__(self, mesh, bag, mount):
        self.model = mesh.model
        self.links = [
            *mesh.links,
            ("openarm_left_hand", CORNERS * [0.10, 0.10, 0.08] + [0, 0, 0.035]),
        ]
        self.bag = bag
        self.mount = mount
        self.tracks = [Tracks(), Tracks()]
        self.latched = None
        self.guard = Guard("/tmp/openarm-hand-rgb-IsaacSim")
        self.guard.stop_only = self.guard.auto_resume = True

    def assess(self, sample, views, q, groups):
        if self.latched is not None:
            return "latched", self.latched
        fast = []
        for i, view in enumerate(views):
            rects = [np.r_[np.min(p, 0), np.max(p, 0)] for p in groups.get(i, [])]
            fast.append(self.tracks[i].update(view["stamp_ns"], rects, horizon=1.15))
        if not any(fast) and self.guard.stationary_left is None:
            return "no_landmarks", None
        project = SimpleNamespace(
            model=self.model,
            links=self.links,
            lf=q[15],
            bag=self.bag,
            wrist_rgb=dict(
                K=views[1]["K"], size=[360, 640], hand_from_wrist=self.mount
            ),
        )
        chest = dict(
            K=views[0]["K"],
            size=[360, 640],
            base_from_chest=views[0]["base_from_optical"],
        )
        left = np.asarray(sample.get("observer_target", q[:7]))
        path = np.c_[np.tile(left, (len(sample["path"]), 1)), sample["path"]]
        # Replay without measured observer velocity cannot grant the
        # stationary-left exemption. The guard also checks target drift.
        guard = self.guard
        velocity = np.asarray(sample.get("observer_velocity", []))
        guard.observer_still = velocity.shape == (7,) and bool(
            np.all(abs(velocity) <= 0.045)
        )
        guard.route = RouteSweep(project, chest, path, bool(sample["loaded"]))
        guard.pose = tuple(q[:15])
        guard.polling_transit = "pouch_prior" not in sample
        guard.route.held_observer = (
            guard.polling_transit and "observer_target" in sample
        )
        shapes = [
            (np.vstack((p, t["delta"])) / 2).tolist()
            for p, t in zip(groups.get(0, []), fast[0], strict=True)
        ]
        stamp = views[1]["stamp_ns"]
        wrist = (
            [[stamp, [stamp, q.tolist()], [t["rect"] for t in fast[1]]]]
            if fast[1]
            else []
        )
        try:
            guard.assess([t["rect"] for t in fast[0]], wrist, shapes)
        except HandStop as exc:
            self.latched = str(exc)
            return "latched", self.latched
        return ("pause" if guard.conflict else "separated"), None
