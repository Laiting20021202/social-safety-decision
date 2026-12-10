"""Adapt the pinned three-bag Trial to printed-pouch RGB pose measurements.

Call install(lab, trial, stock) after Stock installs its wrist render hook.
The optional stock.request_rgb_view(prior_matrix, phase, attempt, loaded) hook
must hold the right hand and use a currently collision-checked observer route.
It returns True when a new viewpoint has been reached, False on refusal.
No current depth, pouch state, or simulator pose is read by this adapter.
"""

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from sim3d.placement_support import backing_report


class RGBStock:
    def __init__(
        self,
        lab,
        trial,
        stock,
        *,
        estimator=None,
        examples=None,
        pose_type=None,
        unseen_type=None,
    ):
        if pose_type is None or unseen_type is None:
            from visual_pouch import PouchPose, UnseenPouch

            pose_type, unseen_type = PouchPose, UnseenPouch
        if estimator is None:
            from sim3d.pouch_rgb import ShelfPrint

            estimator = ShelfPrint()
        self.lab, self.t, self.stock = lab, trial, stock
        self.Pose, self.Unseen = pose_type, unseen_type
        self.estimator = estimator
        self.examples = (
            examples
            if examples is not None
            else json.loads(Path(__file__).with_name("film-prior.json").read_text())[
                "examples"
            ]
        )
        self.events = []
        self.bag = None
        self.count = {}
        self.released = False
        self.release_anchor = None
        self.last_seen = None
        self.last_failure = None
        self.last_view_tick = None
        self.objects = {}
        self.last_held_fit = None

    def _sync_bag(self):
        if self.bag != self.t.bag:
            self.bag = self.t.bag
            self.count = {}
            self.released = False
            self.release_anchor = None
            self.last_seen = None
            self.last_failure = None
            self.last_view_tick = None
            self.last_held_fit = None
            self.stock.loaded = False
            self.events.append(
                {"event": "bag_reset", "bag": self.bag + 1, "tick": self.t.tick}
            )

    def world_objects(self):
        """Return independent known-world records with explicit pose provenance.

        These objects remain collision geometry; they are not free-space masks.
        A detach FK prediction uses a prior successful held RGB measurement.
        It is replaced only by a successful released RGB fit. Failed fits never
        refresh the source, and previous bags remain present across bag resets.
        """
        return deepcopy([self.objects[key] for key in sorted(self.objects)])

    def _tool_pose(self):
        matrix = np.asarray(
            self.t.arm.fk(self.t.robot.get_joint_positions()[self.t.ri]), float
        )
        if matrix.shape != (4, 4) or not np.allclose(matrix[3], [0, 0, 0, 1]):
            raise self.Unseen("Invalid exposure-time right tool FK")
        return self._pose(matrix[:3, 3], matrix[:3, :3]).matrix()

    def _detach_prior(self):
        """Keep a traceable world object while fresh release perception runs."""
        if self.last_held_fit is None:
            self.events.append(
                {
                    "event": "detach_unknown",
                    "bag": self.bag + 1,
                    "tick": self.t.tick,
                    "reason": "No successful held RGB measurement",
                }
            )
            return
        source = self.last_held_fit
        tip = self._tool_pose()
        predicted = tip @ np.linalg.solve(
            source["source_tool_pose"], source["source_rgb_pose"]
        )
        # Validation is shared with measured poses; prediction never marks a
        # release measurement usable or certifies standing/row inspection.
        pose = self._pose(predicted[:3, 3], predicted[:3, :3]).matrix()
        object_id = f"pouch_{self.bag + 1}"
        obj = {
            "id": object_id,
            "pose": pose.tolist(),
            "half": [0.020, 0.075, 0.100],
            "source_kind": "released_fk_prior",
            "source_tick": source["source_tick"],
            "source_rgb_array_sha256": list(source["source_rgb_array_sha256"]),
            "pose_tick": int(self.t.tick),
            "source_rgb_pose": source["source_rgb_pose"].tolist(),
            "source_tool_pose": source["source_tool_pose"].tolist(),
            "release_tool_pose": tip.tolist(),
        }
        self.objects[object_id] = obj
        self.events.append(
            {
                "event": "detach_fk_prior",
                "bag": self.bag + 1,
                "tick": self.t.tick,
                "world_object": deepcopy(obj),
            }
        )

    def _pose(self, center, rotation):
        center, rotation = np.asarray(center, float), np.asarray(rotation, float)
        if (
            center.shape != (3,)
            or rotation.shape != (3, 3)
            or not np.isfinite(center).all()
            or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=0.015)
            or not np.isclose(np.linalg.det(rotation), 1, atol=0.015)
        ):
            raise self.Unseen("Invalid RGB/FK pouch pose")
        return self.Pose(center.copy(), Rotation.from_matrix(rotation).as_matrix())

    def _copy(self, pose):
        return self._pose(pose.center, pose.rotation)

    def _template_prior(self, phase):
        entries = self.examples.get(phase)
        if not entries:
            return None
        entry = entries[min(self.count.get(phase, 0), len(entries) - 1)]
        centers, rotations = (
            np.asarray(entry["centers"]),
            np.asarray(entry["rotations"]),
        )
        center, facing = centers.mean(0), rotations[len(rotations) // 2]
        if bool(entry["released"]) != self.released:
            return None
        if not self.released:
            tip = self.t.arm.fk(self.t.robot.get_joint_positions()[self.t.ri])
            return self._pose(tip[:3, :3] @ center + tip[:3, 3], tip[:3, :3] @ facing)
        if self.release_anchor is None:
            return None
        # Only relative post-release changes are reused. The recorded packet0
        # absolute world position can never become packet1/2's pose estimate.
        reference = self.examples["after_opening"][0]
        ref_center = np.asarray(reference["centers"]).mean(0)
        ref_rotations = np.asarray(reference["rotations"])
        ref_rotation = ref_rotations[len(ref_rotations) // 2]
        change = self.release_anchor.rotation @ ref_rotation.T
        return self._pose(
            change @ (center - ref_center) + self.release_anchor.center, change @ facing
        )

    def support(self):
        if self.t.on_shelf:
            previous = self.t.on_shelf[-1]
            normal = np.asarray(previous.rotation[:, 0], float)
            offset = float(np.quantile(previous.boundary() @ normal, 0.04))
            return normal, offset, "previous_rgb_pose"
        return (
            np.array([1.0, 0.0, 0.0]),
            float(self.t.fixture["board_x_m"]),
            "surveyed_board",
        )

    def observe_cameras(self, *, settle_render=False):
        # Physics ticks are advanced by locate_film before this call. Updating
        # the camera transform and rendering does not read a packet's GT pose.
        for _ in range(6 if settle_render else 2):
            self.stock.wrist_render()
        result = {
            "tick": self.t.tick,
            "time_s": self.t.tick / self.lab.HZ,
            "source": "dual_rgb_print",
            "current_depth_used": False,
            "right_tool_pose": self._tool_pose(),
        }
        for name, camera, pose in (
            ("chest", self.t.chest, self.t.fixture["chest_base_from_optical"]),
            ("left", self.t.side, self.stock.avatar_pose),
        ):
            rgba = camera.get_rgba()
            if rgba is None or rgba.shape != (360, 640, 4):
                raise self.Unseen(f"No complete current {name} RGB frame")
            rgb = np.asarray(rgba[:, :, :3]).copy()
            K, pose = (
                np.asarray(camera.get_intrinsics_matrix(), float),
                np.asarray(pose, float),
            )
            if (
                rgb.dtype != np.uint8
                or K.shape != (3, 3)
                or pose.shape != (4, 4)
                or not np.isfinite(K).all()
                or not np.isfinite(pose).all()
            ):
                raise self.Unseen(f"Invalid {name} RGB calibration")
            result.update(
                {
                    f"{name}_rgb": rgb,
                    f"{name}_K": K.copy(),
                    f"base_from_{name}": pose.copy(),
                    f"{name}_rgb_array_sha256": hashlib.sha256(
                        rgb.tobytes()
                    ).hexdigest(),
                }
            )
        return result

    def _estimate(self, view, candidates):
        estimates = []
        normal, offset, _ = self.support()
        for camera in ("chest", "left"):
            available = []
            for label, prior in candidates:
                result = self.estimator.camera_estimate(
                    view[f"{camera}_rgb"],
                    view[f"{camera}_K"],
                    view[f"base_from_{camera}"],
                    prior.boundary(),
                    prior.center,
                    prior.rotation,
                )
                if result is None:
                    continue
                center, rotation, count, rms = result
                pose = self._pose(center, rotation)
                if not np.isfinite(rms) or rms > 1.9 or count < 9:
                    continue
                # Identical prints on previous packets must not be mistaken for
                # the current packet in front of their measured support surface.
                if self.t.on_shelf and pose.center @ normal > offset - 0.006:
                    continue
                available.append((pose, int(count), float(rms), camera, label))
            if available:
                estimates.append(
                    min(available, key=lambda item: item[2] / np.sqrt(item[1]))
                )
        if not estimates:
            return None
        if len(estimates) == 2:
            first, second = estimates[0][0], estimates[1][0]
            angle = Rotation.from_matrix(first.rotation.T @ second.rotation).magnitude()
            if np.linalg.norm(
                first.center - second.center
            ) > 0.022 or angle > np.deg2rad(18):
                return None
        return min(estimates, key=lambda item: item[2] / np.sqrt(item[1]))

    def locate_film(self, prior, phase):
        if self.bag != self.t.bag and bool(getattr(self.stock, "loaded", False)):
            raise ValueError(
                "New RGB bag must be synchronized before grasping; "
                "measurement cannot detach an already loaded gripper"
            )
        self._sync_bag()
        prior = self._copy(prior)
        if phase == "after_opening" and not self.released:
            self.stock.loaded = False
            self.released = True
            self.release_anchor = self._copy(prior)
            self._detach_prior()
        if phase == "after_opening":
            # Release completed before entering this phase. Re-observation may
            # emit another map probe before a withdraw route is prepared.
            self.stock.loaded = False
        if phase == "row_inspection" and not self.released:
            raise self.Unseen(
                "Row inspection requested before this packet was released"
            )
        template = self._template_prior(phase)
        self.count[phase] = self.count.get(phase, 0) + 1
        candidates = [("caller_fk_or_last_rgb", prior)]
        if template is not None:
            candidates.append(("phase_template_relative", template))
        if self.last_seen is not None and self.released:
            candidates.append(("last_rgb_pose", self._copy(self.last_seen)))
        # The registered feed may be hidden and is assisted by the operator.
        # Preserve the raised shelf view; only Trial's existing bilateral
        # contact branch may carry an unmeasured held prior to visible hover.
        retained_feed_view = phase == "after_lift"
        attempts = 1 if retained_feed_view else 3
        for attempt in range(attempts):
            keep_view = getattr(self.stock, "ensure_rgb_view", None)
            if not retained_feed_view and callable(keep_view):
                keep_view(
                    prior.matrix(),
                    phase,
                    not self.released and self.t.tool_from_film is not None,
                )
            self.t.hold(0.12)
            if not self.released and self.t.tool_from_film is not None:
                tip = self.t.arm.fk(self.t.robot.get_joint_positions()[self.t.ri])
                candidates[0] = (
                    "current_encoder_fk",
                    self.Pose.from_matrix(tip @ self.t.tool_from_film),
                )
            view = self.observe_cameras(settle_render=True)
            if self.last_view_tick is not None and view["tick"] <= self.last_view_tick:
                raise self.Unseen(
                    "RGB observation did not advance its simulation exposure"
                )
            self.last_view_tick = view["tick"]
            # The last *measured* print moves with the tool, including across
            # a brief occlusion. Never carry the prediction across release.
            search = candidates.copy()
            source = self.last_held_fit
            if (not self.released and source is not None and self.t.tool_from_film is not None
                    and 0 < view["tick"] - source["source_tick"] <= self.lab.HZ):
                current = view["right_tool_pose"] @ np.linalg.solve(
                    source["source_tool_pose"], source["source_rgb_pose"])
                search.append(("last_held_rgb_fk", self.Pose.from_matrix(current)))
            estimate = self._estimate(view, search)
            normal, support, support_source = self.support()
            event = {
                "bag": self.bag + 1,
                "tick": view["tick"],
                "phase": phase,
                "attempt": attempt,
                "method": "print_rgb_pnp",
                "current_depth_used": False,
                "usable": estimate is not None,
                "support_source": support_source,
                "support_normal": normal.tolist(),
                "support_offset_m": support,
                "wrist_pose": view["base_from_left"].tolist(),
                "rgb_array_sha256": [
                    view[f"{name}_rgb_array_sha256"] for name in ("chest", "left")
                ],
            }
            if estimate is not None:
                film, count, rms, camera, seed = estimate
                event.update(
                    center_m=film.center.tolist(),
                    rotation=film.rotation.tolist(),
                    samples=count,
                    rms_px=rms,
                    camera=camera,
                    prior_source=seed,
                )
                release_blocked = False
                if phase in (
                    "after_seating",
                    "before_bracing",
                    "repair_backing",
                    "verify_bottom",
                ):
                    report = backing_report(film.boundary(), normal, support)
                    bottom_gap = float(
                        film.boundary()[:, 2].min() - self.t.fixture["deck_z_m"]
                    )
                    # Match the pinned native release condition, leaving its
                    # existing vertical correction loop free to finish first.
                    bottom_ready = bool(
                        abs(bottom_gap) <= 0.0055 and film.rotation[2, 2] > 0.65
                    )
                    release_blocked = bool(
                        phase == "verify_bottom"
                        and bottom_ready
                        and not report["backing_ready"]
                    )
                    report.update(
                        bottom_gap_m=bottom_gap,
                        native_bottom_ready=bottom_ready,
                        release_blocked=release_blocked,
                    )
                    event["placement_support"] = report
                self.events.append(event)
                self.t.camera_poses.append(event)
                self.last_seen = self._copy(film)
                self.t.last_film = film
                self.t.film_measured_in_grip = not self.released
                self.t.fully_observed_welds = False
                self.t.observed_side_welds = False
                self.t.recent_welds = False
                self.last_failure = None
                if phase == "after_opening":
                    self.release_anchor = self._copy(film)
                if not self.released:
                    self.last_held_fit = {
                        "source_tick": int(view["tick"]),
                        "source_rgb_array_sha256": list(event["rgb_array_sha256"]),
                        "source_rgb_pose": film.matrix().copy(),
                        "source_tool_pose": view["right_tool_pose"].copy(),
                    }
                if self.released:
                    object_id = f"pouch_{self.bag + 1}"
                    self.objects[object_id] = {
                        "id": object_id,
                        "pose": film.matrix().tolist(),
                        "half": [0.020, 0.075, 0.100],
                        "source_tick": int(view["tick"]),
                        "source_rgb_array_sha256": list(event["rgb_array_sha256"]),
                        "source_kind": "dual_rgb_print",
                    }
                if release_blocked:
                    raise ValueError(
                        "RGB release backing unconfirmed: "
                        f"gap {report['backing_gap_m'] * 1000:.1f} mm after bracing; "
                        "pouch remains held"
                    )
                return film
            event["reason"] = "No consistent current printed-pouch PnP measurement"
            self.events.append(event)
            self.t.camera_poses.append(event)
            if attempt == 0 and len(search) > len(candidates) and attempts > 1:
                event["recovery"] = "stationary_reobserve"
                continue
            request = getattr(self.stock, "request_rgb_view", None)
            if attempt == attempts - 1 or not callable(request):
                break
            if not request(
                prior.matrix(),
                phase,
                attempt + 1,
                not self.released and self.t.tool_from_film is not None,
            ):
                break
        detail = (
            "in retained shelf view"
            if retained_feed_view
            else "after checked viewpoint attempts"
        )
        message = f"{phase}: pouch print unobserved {detail}"
        self.last_failure = phase, self.t.tick, message
        raise self.Unseen(message)

    def observe_from_free_space(self, phase):
        # locate_film already requested the bounded left-hand view search. Never
        # fall through to the old right-arm/RGB-D search after that search fails.
        if self.last_failure and self.last_failure[:2] == (phase, self.t.tick):
            raise self.Unseen(self.last_failure[2])
        prior = self.t.last_film
        if self.t.tool_from_film is not None:
            tip = self.t.arm.fk(self.t.robot.get_joint_positions()[self.t.ri])
            prior = self.Pose.from_matrix(tip @ self.t.tool_from_film)
        return self.locate_film(prior, phase)

    def measure(self, *_args, **_kwargs):
        raise self.Unseen(
            "Legacy RGB-D FilmObserver.measure is disabled by the RGB adapter"
        )


def install(lab, trial, stock, **options):
    """Enable the pinned visual branches without constructing the legacy RGB-D stack.

    Trial still owns simulation physics/scoring and appends on_shelf only after
    our successful row_inspection. Those audit reads are not pose measurements.
    The caller reports rgb_only_visual instead of claiming legacy --visual-servo.
    """
    if trial.predictor is not None or trial.geometry is not None:
        raise ValueError(
            "RGB stock adapter requires the dual runner, not legacy RGB-D prediction"
        )
    adapter = RGBStock(lab, trial, stock, **options)
    record = json.loads((lab.grip_dir / "taught-route.json").read_text())["packets"][0]
    trial.feed_mark = lab.Target(
        np.asarray(record["feed_center_m"]), np.asarray(record["feed_rotation"])
    )
    trial.src = trial.nominal
    trial.film_observer = adapter
    trial.rgb_only_visual = True
    trial.locate_film = adapter.locate_film
    trial.observe_from_free_space = adapter.observe_from_free_space
    trial.observe_cameras = adapter.observe_cameras
    trial.read_cameras = adapter.observe_cameras
    if trial.standing is None:
        trial.standing = lab.StandingAudit(trial.fixture, lab.HZ)
    # Stock also synchronizes at each subsequent approach, before closing.
    adapter._sync_bag()
    return adapter
