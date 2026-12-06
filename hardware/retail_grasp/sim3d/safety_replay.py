"""Render the archived sensor geometry and the candidate actually sent to MoveIt."""

import json
import os
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from active.metric import SelfFilter, bounds
from active.sweep import RouteSweep
from active.vision import CORNERS
from active.worker import grasp_transform
from route import JOINTS, LEFT_FINGER, SHELF
from single.live_view import decode_map
from single.route_view import hand_boxes
from taught import load_route


class SafetyReplay:
    def __init__(self, folder, assets):
        self.folder = folder
        self.robot = SelfFilter.load((folder / "model/native.urdf").read_text(), assets)
        self.reference = json.loads((folder / "reference.json").read_text())
        self.camera = np.asarray(self.reference["base_from_chest"])
        self.bag = grasp_transform(load_route()["packets"][0])
        self.project = self.make_projector()

    @staticmethod
    def make_projector():
        x = np.array([0.72, 0.69, 0.0])
        y = np.array([-0.46, 0.48, 0.75])
        scale = 620.0

        def project(points):
            local = np.asarray(points) - [0.24, -0.11, 0.35]
            return np.column_stack(
                (400.0 + scale * (local @ x), 337.0 - scale * (local @ y))
            )

        return project

    def fk(self, q):
        frames = self.robot.model.frames(dict(zip((*JOINTS, LEFT_FINGER), q)))
        base = np.linalg.inv(frames["openarm_body_link0"])
        return {name: (base @ T)[:3, 3] for name, T in frames.items()}

    @staticmethod
    def caption(im, text, xy, color=(230, 228, 221), scale=0.56):
        cv2.putText(
            im, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA
        )

    def poly(self, im, points, color, width=1):
        xy = self.project(points)
        xy = np.clip(xy, -2000, 2000).astype("i4")
        cv2.polylines(im, [xy], False, color, width, cv2.LINE_AA)
        return xy

    def wire(self, im, center, size, rotation, color):
        vertices = (CORNERS * size / 2) @ rotation.T + center
        for index in range(8):
            for dim in (1, 2, 4):
                if not index & dim:
                    self.poly(im, vertices[[index, index + dim]], color)

    def header(self, image):
        cv2.rectangle(image, (0, 0), (799, 68), (29, 25, 21), -1)
        self.caption(
            image, "TEMPORAL MASt3R    /    SAFETY DECISION", (21, 34), scale=0.82
        )
        self.caption(image, "BASE FRAME   |   100 mm grid", (23, 61), (158, 151, 137))

    def draw(self, record, q, poses):
        image = np.full((740, 800, 3), (29, 25, 21), dtype="u1")
        for i in range(-3, 5):
            x = i * 0.1
            self.poly(image, [[x, -0.40, 0.0], [x, 0.28, 0.0]], (53, 50, 45))
            self.poly(image, [[-0.10, x, 0.0], [0.59, x, 0.0]], (53, 50, 45))
        if record is None:
            self.header(image)
            self.caption(
                image, "Waiting for the first requested observation", (25, 677)
            )
            return image
        num = record["seq"]
        map_path = self.folder / f"sample-{num:03d}-map.json"
        scene_path = self.folder / f"world-{num:03d}.json"
        scene = json.loads(scene_path.read_text()) if scene_path.is_file() else None
        arm = self.fk(q)
        if scene is not None and map_path.is_file():
            packet = json.loads(map_path.read_text())
            xyz, rgb = decode_map(packet, packet["stamp_ns"])["surface"]
            origin = self.camera[:3, 3]
            xyz = origin + (xyz - origin) * scene["scale"]
            valid = np.all(
                (xyz > [0.02, -0.43, 0.0]) & (xyz < [0.65, 0.30, 0.64]), axis=1
            )
            pts = self.project(xyz[valid][::5]).astype(int)
            colors = np.minimum(245, 0.8 * rgb[valid][::5, ::-1] + 40).astype("u1")
            for (u, v), bgr in zip(pts, colors):
                if 90 < v < 565 and 10 < u < 790:
                    image[v - 1 : v + 1, u - 1 : u + 1] = bgr
        raw_path = np.c_[np.tile(q[:7], (len(poses), 1)), poses]
        tip = np.array(
            [
                self.fk(np.r_[a, q[15]])[SHELF["tip_link"]]
                for a in np.vstack(
                    (raw_path[:: max(1, len(raw_path) // 60)], raw_path[-1])
                )
            ]
        )
        track_color = (
            (114, 216, 61) if record["action"] == "proceed" else (108, 131, 240)
        )
        revised = None
        if record["action"] == "reroute":
            alternative = np.asarray(record["path"])
            dense = np.vstack([np.linspace(a, b, 10) for a, b in pairwise(alternative)])
            revised = [
                self.fk(np.r_[q[:7], x, q[14:]])[SHELF["tip_link"]] for x in dense
            ]
        links = self.robot.links + [
            ("openarm_left_hand", CORNERS * [0.1, 0.1, 0.08] + [0.0, 0.0, 0.035])
        ]
        project = SimpleNamespace(
            model=self.robot.model, links=links, lf=q[15], bag=self.bag
        )
        sweep = RouteSweep(project, self.reference, raw_path, bool(record["loaded"]))
        envelopes = sweep.hand_envelope(False, detailed=True)
        # Show a uniform subset of the same per-link visual envelope used by
        # RViz. The separate orange obstacle boxes are all displayed.
        indices = np.linspace(0, len(envelopes) - 1, min(10, len(envelopes)), dtype=int)
        shown = list(hand_boxes(self.reference, [envelopes[i] for i in indices]))
        for center, size, R in shown:
            self.wire(image, center, size, R, (151, 105, 73))
        segments = [
            [arm[f"openarm_{side}_link{i}"] for i in range(1, 8)]
            + [arm[f"openarm_{side}_hand"]]
            for side in ("left", "right")
        ]
        for i, path in enumerate(segments):
            self.poly(image, path, (220, 174, 206) if i else (130, 155, 182), 3)
        self.poly(image, tip, track_color, 3)
        if revised is not None:
            self.poly(image, revised, (89, 212, 254), 4)
        obst = [] if scene is None else bounds(scene["boxes_mm"])
        for lo, hi in obst:
            self.wire(image, (lo + hi) / 2, hi - lo, np.eye(3), (60, 168, 250))
        self.header(image)
        cv2.rectangle(image, (0, 576), (800, 739), (34, 29, 24), -1)
        for text, x, color in (
            ("TCP candidate", 24, track_color),
            ("Swept hand/pouch", 238, (152, 127, 102)),
            ("Obstacle boxes", 492, (60, 168, 250)),
            *((("Replan", 680, (89, 212, 254)),) if revised is not None else ()),
        ):
            cv2.rectangle(image, (x, 592), (x + 11, 603), color, -1)
            self.caption(image, text, (x + 18, 604))
        if len(obst):
            sizes = (obst[:, 1] - obst[:, 0]) * 1000
            longest = sizes[np.argmax(np.prod(sizes, axis=1))]
            measure = " x ".join(str(round(v)) for v in longest)
            legend = f"{len(obst)} obstacle boxes  |  Largest boxed volume {measure} mm (X x Y x Z)"
        elif scene is None or scene.get("covered"):
            legend = "3D area unknown   |   no current verified obstacle dimensions"
        else:
            legend = "0 obstacle boxes in this checked scene"
        self.caption(image, legend, (24, 630), scale=0.58)
        if shown:
            size = max((size for _, size, _ in shown), key=np.prod)
            measure = " x ".join(str(round(1000 * v)) for v in size)
            self.caption(
                image,
                f"Largest displayed sweep box {measure} mm (chest axes)",
                (24, 653),
                scale=0.51,
            )
        label = {
            "proceed": "MOVE  |  path validated",
            "reroute": "REPLAN  |  new path validated",
            "hold": "HOLD  |  movement withheld",
        }[record["action"]]
        self.caption(image, label, (24, 685), track_color, scale=0.75)
        why = record.get("reason") or f"MoveIt checked {record.get('checks', 0)} states"
        self.caption(image, f"#{num:02d}   {why[:82]}", (24, 716), scale=0.52)
        return image


def assets_path():
    site = Path(os.environ.get("OPENARM_SIM_SITE", Path(__file__).resolve().parents[3]))
    return Path(
        os.environ.get(
            "OPENARM_DESCRIPTION_ROOT", site / ".openarm-vendor/nuc-v10-description"
        )
    )
