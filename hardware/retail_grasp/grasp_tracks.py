"""Track the stocked pouch through grasp and release in the two calibrated RGB views."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from active.pouch import HALF_THICKNESS, pairs, print_templates, reference_bounds
from geometry import features
from relative_boxes import HELD_SIZE
from route_view import CORNERS
from sim3d.dual_world import project
from sim3d.pouch_rgb import solve_print
from sim3d.temporal_pair import ORIGIN, SHAPE, VOXEL_M

FRESH_POUCH_NS = 650_000_000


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
        self.package_size = np.array([HELD_SIZE[0], *dimensions], float)
        self.command = self.measurement = self.reacquire_candidate = None
        self.visibility = None

    def set_grip(self, wire, released, corrected, stamp):
        self.reacquire_candidate = self.visibility = self.reobserved = None
        self.last_print = {}
        if wire is None:
            self.command = self.measurement = None
            self.size = getattr(self, "package_size", HELD_SIZE).copy()
            return
        if self.command is None:
            self.size = getattr(self, "package_size", HELD_SIZE).copy()
        self.command = (stamp, "placed" if released else "held", wire_pose(wire), corrected)
        self.measurement = None

    @staticmethod
    def displayable(obj, now):
        return obj is not None and obj["since"] <= now

    @staticmethod
    def label(obj, now):
        name = "Placed pouch" if obj["phase"] == "placed" else "Held pouch"
        if obj["state"] == "observed":
            return f"{name} / {'+'.join(obj['eyes'])} + Thor"
        if obj["state"] == "reobserved":
            return f"{name} / Print + Thor reobserved"
        if obj["state"] == "partial":
            return f"{name} / Partial occlusion"
        if obj["state"] == "fk":
            return f"{name} / FK"
        return f"{name} / Occluded / Last seen" if obj["stamp"] else f"{name} / Release pose"

    def current(self, stamp, tip, *, now=None):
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
        state = "fk" if phase == "held" else "occluded"
        size = self.size
        visibility = self.visibility
        evidence_stamp = observed
        if now is None:
            now = stamp
        if observed and now - observed <= FRESH_POUCH_NS:
            state = "observed"
        if (visibility is not None and visibility[0] is command
                and observed < visibility[1] <= stamp):
            evidence_stamp, partial = visibility[1:]
            if partial is not None and now - evidence_stamp <= FRESH_POUCH_NS:
                state, size = "partial", partial
            else:
                state = "fk" if phase == "held" else "occluded"
        reobserved = self.reobserved
        if (reobserved is not None and reobserved[0] is command
                and observed < reobserved[1] <= stamp and now - reobserved[1] <= FRESH_POUCH_NS
                and (visibility is None or visibility[1] <= reobserved[1])):
            state, evidence_stamp = "reobserved", reobserved[1]
        return dict(phase=phase, frame=frame, offset=pose, since=since, stamp=observed,
                    evidence_stamp=evidence_stamp, eyes=eyes, corrected=corrected,
                    state=state, size=size)

    def voxel_boundary(self, frame, outputs, size, placed):
        """Recover a bounded display extent from this E output and its live surface."""
        probability, geometry = outputs.get("probability"), outputs.get("geometry")
        if "target_ijk" in outputs:
            good = np.zeros(SHAPE, dtype=bool)
            good[tuple(outputs["target_ijk"].T)] = True
            live = np.zeros_like(good)
            live[tuple(outputs["surface_ijk"].T)] = True
            live &= good
        elif probability is not None and geometry is not None:
            good = probability[2] >= .60
            live = good & (geometry[0] > 76)
        else:
            return None
        center, axes = frame[:3, 3], frame[:3, :3]
        limit = self.package_size / 2
        rear = reference_bounds(self.scene) if placed else None

        def near_box(mask):
            points = ORIGIN + (np.argwhere(mask) + .5) * VOXEL_M
            if rear is not None:
                points = points[~((points >= rear[0] - .006) & (points <= rear[1] + .006)).all(1)]
            local = (points - center) @ axes
            return local[(np.abs(local) <= limit + VOXEL_M).all(axis=1)]

        current = near_box(live)
        if len(current) < 5 or np.ptp(current[:, 1:], axis=0).max() < .025:
            return None
        local = near_box(good)
        if len(local) == 0:
            return None
        extent = 2*np.max(np.abs(local), axis=0) + VOXEL_M
        return np.clip(extent, size, np.maximum(size, self.package_size + VOXEL_M))

    def update(self, views, outputs, tip):
        stamp = min(v["stamp_ns"] for v in views)
        command = self.command
        prior = self.current(stamp, tip)
        if prior is None:
            return
        if (self.visibility is not None and self.visibility[0] is command and stamp <= self.visibility[1]
                or stamp <= prior["stamp"]):
            return
        frame = prior["frame"]
        size = self.size
        corners = CORNERS * size/2 @ frame[:3, :3].T + frame[:3, 3]
        reacquire = (prior["phase"] == "placed"
                     and stamp-(prior["stamp"] or command[0]) > 650_000_000)
        placed = prior["phase"] == "placed"
        fits = self.observations(views, outputs, frame, corners, placed, wide=False)
        wide = reacquire and not fits
        if wide:
            fits = self.observations(views, outputs, frame, corners, placed, wide=True)
        if self.command is not command:
            return
        self.visibility = command, stamp, self.voxel_boundary(frame, outputs, size, placed)
        if not fits:
            if placed and prior["stamp"] and self.print_reobserved(views, outputs, frame):
                self.reobserved = command, stamp
            return
        # The oblique wrist image can provide reliable geometric returns
        # without enough unwarped artwork for a second PnP fit.
        if len(fits) == 1 and (wide or np.linalg.norm(fits[0][1]-frame[:3, 3]) > .05 or
                Rotation.from_matrix(frame[:3, :3].T @ fits[0][2]).magnitude() > np.deg2rad(37)):
            if not (reacquire and len(views) == 2 and self.stereo_confirmation(views, outputs, fits[0], stamp)):
                return
        if len(fits) == 2 and (np.linalg.norm(fits[0][1]-fits[1][1]) > .025 or
                Rotation.from_matrix(fits[0][2].T @ fits[1][2]).magnitude() > np.deg2rad(20)):
            return
        weights = np.array([fit[3] for fit in fits])
        observed = np.eye(4)
        observed[:3, 3] = np.average([fit[1] for fit in fits], axis=0, weights=weights)
        observed[:3, :3] = Rotation.from_matrix([fit[2] for fit in fits]).mean(weights=weights).as_matrix()
        local = np.linalg.solve(tip, observed) if prior["phase"] == "held" else observed
        if self.command is command:
            widths = np.max([fit[4] for fit in fits], axis=0)
            self.size = np.r_[self.package_size[0],
                              np.clip(widths + 2*VOXEL_M, .90*self.package_size[1:], self.package_size[1:])]
            self.measurement = command, stamp, local, [fit[0] for fit in fits]
            self.visibility = command, stamp, None
            self.reobserved = None
            self.last_print = {view["camera_id"]: self.print_patch(view, observed)[0] for view in views}

    def print_patch(self, view, frame):
        y, z = self.package_size[1:] * .40
        face = np.array([[-HALF_THICKNESS, sy*y, sz*z]
                         for sy, sz in [(-1, -1), (1, -1), (1, 1), (-1, 1)]])
        world = face @ frame[:3, :3].T + frame[:3, 3]
        pixels, depth = project(world, view)
        image = cv2.imdecode(np.frombuffer(view["jpeg"], "u1"), cv2.IMREAD_GRAYSCALE)
        if (depth.min() <= .14 or (pixels < 0).any() or
                (pixels >= image.shape[1::-1]).any()):
            return None, pixels
        size = (96, 120)
        canonical = np.float32([[0, 0], [95, 0], [95, 119], [0, 119]])
        transform = cv2.getPerspectiveTransform(pixels.astype("f4"), canonical)
        return cv2.warpPerspective(image, transform, size), pixels

    def print_reobserved(self, views, outputs, frame):
        """Confirm the last placed pose with fresh artwork and front-face returns."""
        rear = reference_bounds(self.scene)
        for i, view in enumerate(views):
            old = self.last_print.get(view["camera_id"])
            if old is None:
                continue
            patch, footprint = self.print_patch(view, frame)
            if patch is None or cv2.matchTemplate(patch, old, cv2.TM_CCOEFF_NORMED)[0, 0] < .92:
                continue
            xyz = outputs["pointmap_base"][i].reshape(-1, 3)
            local = (xyz - frame[:3, 3]) @ frame[:3, :3]
            good = ((outputs["point_confidence"][i].ravel() > 1.)
                    & (abs(local[:, 0]+HALF_THICKNESS) < .020)
                    & (abs(local[:, 1:]) < self.package_size[1:]*.40).all(1)
                    & ~((xyz >= rear[0]-.006) & (xyz <= rear[1]+.006)).all(1))
            pixels = outputs["image_uv"][i].reshape(-1, 2)[good]
            inside = np.array([cv2.pointPolygonTest(footprint.astype("f4"), tuple(map(float, pt)), False) >= 0
                               for pt in pixels], dtype=bool)
            points = local[good][inside]
            if len(points) >= 8 and (np.ptp(points[:, 1:], axis=0) >= [.040, .045]).all():
                return True
        return False

    def observations(self, views, outputs, frame, corners, placed, *, wide):
        margin = 60 if wide else 16
        fits = []
        rear = reference_bounds(self.scene) if placed else None
        for i, view in enumerate(views):
            eye_fits = []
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
                                      max_shift=.105 if wide else .05,
                                      max_angle=65. if wide else 37.)
                except cv2.error:
                    continue
                if fit is None:
                    continue
                center, axes, matches, rms = fit
                if placed:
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
                           (abs(pts[:, 1:]) < self.package_size[1:]/2).all(axis=1) &
                           (pix >= [x, y]).all(axis=1) & (pix < [X, Y]).all(axis=1))
                if placed:
                    support &= ~((xyz >= rear[0] - .006) & (xyz <= rear[1] + .006)).all(1)
                if support.sum() >= 8:
                    amount = np.ptp(pts[support, 1:], axis=0)
                    if (amount >= self.package_size[1:] * [.46, .48]).all():
                        eye_fits.append((view["camera_id"], center, axes, matches/max(rms, .4), amount))
            if eye_fits and all(np.linalg.norm(fit[1] - eye_fits[0][1]) <= .020 for fit in eye_fits):
                fits.append(max(eye_fits, key=lambda fit: fit[3]))
        return fits

    def stereo_confirmation(self, views, outputs, fit, stamp):
        eye, center, axes, _, _ = fit
        i = next(i for i, view in enumerate(views) if view["camera_id"] != eye)
        xyz = outputs["pointmap_base"][i].reshape(-1, 3)
        valid = ((outputs["point_confidence"][i].ravel() > 1.)
                 & (xyz[:, 0] < self.scene["occupied_front_m"] - .005))
        local = (xyz[valid]-center) @ axes
        near_plane = (abs(local[:, 0]+HALF_THICKNESS)<.024) & (abs(local[:, 1:])<HELD_SIZE[1:]/2).all(axis=1)
        bounds = reference_bounds(self.scene)
        rear = bounds.mean(axis=0) + CORNERS*((bounds[1]-bounds[0])/2+.008)
        uv, depth = project(rear, views[i])
        if min(depth) <= .08:
            return False
        outline = cv2.convexHull(uv.astype("f4"))
        pixels = outputs["image_uv"][i].reshape(-1, 2)[valid][near_plane]
        beyond_rear = [cv2.pointPolygonTest(outline, tuple(map(float, pt)), True)<-2 for pt in pixels]
        patch = local[near_plane][beyond_rear]
        if len(patch)<12 or (np.ptp(patch[:, 1:], axis=0)<[.040,.055]).any():
            self.reacquire_candidate = None
            return False
        previous = self.reacquire_candidate
        self.reacquire_candidate = stamp, center, axes
        return (previous is not None and 0 < stamp-previous[0] <= 1_500_000_000
                and np.linalg.norm(center-previous[1])<.016
                and Rotation.from_matrix(axes.T @ previous[2]).magnitude()<np.deg2rad(10))
