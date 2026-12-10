"""Exposure-matched adapter for the single-pouch RViz reconstruction."""

import json
import os

import numpy as np

from active.metric import SelfFilter, World
from hand_tracks import Tracks, components
from live_view import display_map
from map_viewer import reference_surface

TOPICS = {
    "reference": "/single_pouch/t0/surface",
    "cloud": "/single_pouch/live/surface",
    "obstacles": "/single_pouch/preview",
}


def configure(layout):
    for display in layout["Visualization Manager"]["Displays"]:
        topic = display.get("Topic", {})
        key = topic.get("Value", "").removeprefix("/openarm_sim/")
        if key not in TOPICS:
            continue
        topic["Value"] = TOPICS[key]
        if key != "obstacles":
            display.update(
                {
                    "Enabled": True,
                    "Color Transformer": "RGB8",
                    "Size (m)": 0.006,
                    "Alpha": 0.48 if key == "reference" else 1.0,
                }
            )
            display["Name"] = (
                "Scene reference (t0 RGB-D)"
                if key == "reference"
                else "MASt3R RGB surface estimate"
            )
        else:
            display["Name"] = "Pouch and hand observations"


def background(anchor):
    # The sensor adapter supplies aligned axial depth in metres and ideal intrinsics.
    return reference_surface(
        (anchor["rgb"][:, :, ::-1], anchor["depth"], anchor["K"]), anchor["pose"]
    )


class HandScene:
    def __init__(self, folder):
        self.folder = folder
        self.tracks = [Tracks(), Tracks()]
        self.world = None
        self.seq = 0

    def read(self, seq):
        stem = f"sample-{seq:03d}"
        packet = self.folder / f"{stem}-map.json"
        if not packet.is_file() or seq <= self.seq:
            return None
        if self.world is None:
            robot = SelfFilter.load(
                (self.folder / "model/native.urdf").read_text(),
                os.environ["OPENARM_DESCRIPTION_ROOT"],
            )
            self.world = World(
                json.loads((self.folder / "reference.json").read_text()), robot
            )
        with np.load(self.folder / f"{stem}.npz") as sample:
            stamp = int(sample["camera_stamps_ns"][0])
            if int(sample["seq"]) != seq or stamp != 10**9 + round(
                int(sample["tick"]) * 1e9 / 120
            ):
                raise ValueError("Pointmap and image exposure differ")
            q = sample["q"]
            exposure = int(sample["exposure_monotonic_ns"])
        annotation = None
        for suffix in ("semantic", "rgbd"):
            source = self.folder / f"{stem}-{suffix}.npz"
            if source.is_file():
                with np.load(source) as data:
                    if (
                        "exposure_monotonic_ns" in data
                        and int(data["exposure_monotonic_ns"]) != exposure
                    ):
                        raise ValueError("SAM and RGB exposures differ")
                    masks = np.stack((data["pouch"][0], data["hand"][0])).astype("u1")
                ids = []
                for cls, mask in enumerate(masks):
                    for track in self.tracks[cls].update(stamp, components(mask)):
                        ids.append([cls, track["id"], *track["center"]])
                annotation = dict(ids=np.asarray(ids).reshape(-1, 4), masks=masks)
                break
        result = display_map(
            json.loads(packet.read_text()),
            stamp,
            annotation,
            q,
            self.world.robot,
            self.world,
        )
        result["arrival"] = exposure * 1e-9
        result["stamp"] = stamp
        self.seq = seq
        return result


def paired_surface(source, sample, surface, objects):
    """Replace a monocular silhouette with its corresponding dual-view returns."""
    from sim3d.dual_world import mask_at, project
    from sim3d.hand_view import visible_hand_boxes

    if not source.is_file():
        return surface, list(objects)
    with np.load(source) as data:
        if "pointmap_base" not in data or not data["hand"].any():
            return surface, list(objects)
        chest = data["hand"][0]
        points = data["pointmap_base"][data["labels"] == 1]
    # A cropped silhouette without enough support stays in the camera panel.
    # Never use these display-only bounds to clear the motion guard.
    found = [o for o in objects if o[0] != 1]
    xyz, colors = surface
    if chest.any() and len(xyz):
        uv, z = project(
            xyz, dict(K=sample["chest_K"], base_from_optical=sample["chest_pose"])
        )
        keep = ~((z > 0) & mask_at(chest, uv))
        xyz, colors = xyz[keep], colors[keep]
    selected = np.zeros(len(points), bool)
    for i, (lo, hi) in enumerate(visible_hand_boxes(source), 1):
        found.append((1, i, (lo + hi) / 2, hi - lo))
        selected |= np.all((points >= lo) & (points <= hi), axis=1)
    hand = points[selected]
    tint = np.broadcast_to(np.array([255, 108, 54], "u1"), hand.shape)
    return (np.vstack((xyz, hand)), np.vstack((colors, tint))), found
