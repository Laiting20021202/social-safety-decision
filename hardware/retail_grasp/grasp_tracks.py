"""Track the stocked pouch through grasp and release in the two calibrated RGB views."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from active.pouch import HALF_THICKNESS, pairs, print_templates
from geometry import features
from relative_boxes import HELD_SIZE
from route_view import CORNERS
from sim3d.dual_world import project
from sim3d.pouch_rgb import solve_print


def wire_pose(points):
    points = np.asarray(points)
    axes = (points[[5, 3, 1]] - points[0]).T
    pose = np.eye(4)
    pose[:3, :3] = axes / np.linalg.norm(axes, axis=0)
    pose[:3, 3] = points.mean(axis=0)
    return pose


def held_adjustment(row, nominal, now):
    from active.pouch import corrected_grasp, jaw_frame
    if (not row or row.get("phase") != "held" or not row.get("eyes")
            or not 0 <= now-row.get("stamp_ns", 0) <= 1_000_000_000):
        return None
    pose = np.asarray(row["tip_from_pouch"])
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        return None
    delta = np.linalg.solve(jaw_frame(nominal), pose)
    roll = np.arctan2(delta[2, 1], delta[1, 1])
    if delta[0, 0] < .98 or abs(delta[0, 3]) > .009:
        return None
    adjustment = [float(delta[1, 3]), float(delta[2, 3]), float(roll)]
    try:
        corrected_grasp(nominal, adjustment, jaw_plane=True)
    except ValueError:
        return None
    return adjustment


class PouchTrack:
    def __init__(self, photo, dimensions, scene):
        self.templates = [(xy * dimensions, desc) for xy, desc in print_templates(photo, (340,))]
        self.scene = scene
        self.command = self.measurement = None

    def set_grip(self, wire, released, corrected, stamp):
        if wire is None:
            self.command = self.measurement = None
            return
        self.command = (stamp, "placed" if released else "held", wire_pose(wire), corrected)
        self.measurement = None

    @staticmethod
    def label(obj, now):
        name = "Placed pouch" if obj["phase"] == "placed" else "Held pouch"
        if obj["stamp"] and now-obj["stamp"] <= 2_000_000_000:
            return f"{name} / {'+'.join(obj['eyes'])} + Thor"
        if obj["phase"] == "placed":
            return name + (" / last seen" if obj["stamp"] else " / release pose")
        return name + (" / FK + last RGB" if obj["stamp"] or obj["corrected"] else " / FK")

    def current(self, stamp, tip):
        command = self.command
        if command is None:
            return None
        since, phase, pose, corrected = command
        if stamp < since or (phase == "held" and tip is None):
            return None
        observation = self.measurement
        observed, eyes = 0, []
        if observation is not None and observation[0] is command and observation[1] <= stamp:
            _, observed, pose, eyes = observation
        frame = tip @ pose if phase == "held" else pose
        return dict(phase=phase, frame=frame, offset=pose, stamp=observed, eyes=eyes, corrected=corrected)

    def update(self, views, outputs, tip):
        stamp = min(v["stamp_ns"] for v in views)
        command = self.command
        prior = self.current(stamp, tip)
        if prior is None:
            return
        frame = prior["frame"]
        corners = CORNERS * HELD_SIZE/2 @ frame[:3, :3].T + frame[:3, 3]
        reacquire = (prior["phase"] == "placed"
                     and stamp-(prior["stamp"] or command[0]) > 650_000_000)
        margin = 60 if reacquire else 16
        fits = []
        for i, view in enumerate(views):
            uv, depth = project(corners, view)
            if min(depth) <= .08:
                continue
            image = cv2.imdecode(np.frombuffer(view["jpeg"], "u1"), cv2.IMREAD_COLOR)
            x, y = np.maximum(0, np.floor(uv.min(axis=0)-margin)).astype(int)
            X, Y = np.minimum(image.shape[1::-1], np.ceil(uv.max(axis=0)+margin)).astype(int)
            if min(X-x, Y-y) < 24:
                continue
            try:
                xy, desc = features(image[y:Y, x:X])
            except ValueError:
                continue
            for yz, pixels in pairs(xy+[x, y], desc, self.templates):
                local = np.column_stack((np.full(len(yz), -HALF_THICKNESS), yz))
                try:
                    fit = solve_print(local, pixels, view["K"], view["base_from_optical"],
                                      frame[:3, 3], frame[:3, :3],
                                      max_shift=.105 if reacquire else .05,
                                      max_angle=65. if reacquire else 37.)
                except cv2.error:
                    continue
                if fit is None:
                    continue
                center, axes, matches, rms = fit
                if prior["phase"] == "placed":
                    lo, hi = np.asarray(self.scene["visible_bounds_m"])
                    if not (lo <= center[:2]).all() or not (center[:2] <= hi).all() or center[0] >= self.scene["occupied_front_m"]-.003:
                        continue
                # An identical print on the shelf is a separate instance. Require
                # current Thor returns inside this face at these source pixels.
                xyz = outputs["pointmap_base"][i].reshape(-1, 3)
                pts = (xyz-center) @ axes
                pix = outputs["image_uv"][i].reshape(-1, 2)
                support = ((outputs["point_confidence"][i].ravel() > 1.) &
                           (abs(pts[:, 0]+HALF_THICKNESS) < .026) &
                           (abs(pts[:, 1:]) < HELD_SIZE[1:]/2).all(axis=1) &
                           (pix >= [x, y]).all(axis=1) & (pix < [X, Y]).all(axis=1))
                if support.sum() >= 8:
                    fits.append((view["camera_id"], center, axes, matches/max(rms, .4)))
        if not fits or self.command is not command:
            return
        # A large pose jump after a finger occludes the print must be
        # reobserved from both eyes before replacing the current track.
        if len(fits) == 1 and (np.linalg.norm(fits[0][1]-frame[:3, 3]) > .05 or
                Rotation.from_matrix(frame[:3, :3].T @ fits[0][2]).magnitude() > np.deg2rad(37)):
            return
        if len(fits) == 2 and (np.linalg.norm(fits[0][1]-fits[1][1]) > .025 or
                Rotation.from_matrix(fits[0][2].T @ fits[1][2]).magnitude() > np.deg2rad(20)):
            return
        weights = np.array([fit[3] for fit in fits])
        observed = np.eye(4)
        observed[:3, 3] = np.average([fit[1] for fit in fits], axis=0, weights=weights)
        observed[:3, :3] = Rotation.from_matrix([fit[2] for fit in fits]).mean(weights=weights).as_matrix()
        local = np.linalg.solve(tip, observed) if prior["phase"] == "held" else observed
        self.measurement = command, stamp, local, [fit[0] for fit in fits]
