"""Three-pouch Isaac scene with a wrist-mounted observer and synchronized RViz evidence."""

import itertools
import json
import time
from pathlib import Path

import numpy as np
from kinematics import Model
from route import JOINTS, LEFT_FINGER


def transit_samples(curve, grip):
    """Sample the executed curve within the planner's 15,000-state limit."""
    count = 401
    while True:
        points = np.array([np.r_[curve(u), grip] for u in np.linspace(0.0, 1.0, count)])
        if points.shape != (count, 8) or not np.isfinite(points).all():
            raise ValueError("Invalid observer transit curve")
        if np.max(abs(np.diff(points[:, :7], axis=0))) <= 0.010:
            return points
        if count == 15000:
            raise ValueError("Observer transit exceeds planner sampling limit")
        count = min(2 * count - 1, 15000)


class Stock:
    def __init__(self, lab, trial, gate):
        self.lab, self.t, self.gate = lab, trial, gate
        self.folder = lab.args.out
        self.views = []
        self.frame = 0
        self.last_probe = -120
        self.previous_probe = 0
        self.proposal = None
        self.loaded = False
        self.plan = None
        self.last_score = None
        self.score_tick = -120
        self.selected_score = 0
        self.model = Model(Path("/recorded.urdf").read_text())
        # The calibration file belongs to this simulator, in the native tool
        # frame. It describes a camera bracket rigidly attached to the wrist.
        self.mount = None
        self.keyframes = self.folder / "frames"
        self.keyframes.mkdir()
        self.telemetry = (self.folder / "telemetry.jsonl").open("w", buffering=1)
        self.step = trial.step
        self.render = trial.world.render
        self.avatar_pose = np.array(trial.fixture["left_base_from_optical"])

    def joints(self):
        q = self.t.robot.get_joint_positions()
        return np.r_[q[self.t.li], q[self.t.ri], q[self.t.grip[0]], q[self.t.lgrip[0]]]

    def hand(self, q):
        frames = self.model.frames(dict(zip((*JOINTS, LEFT_FINGER), q)))
        return np.linalg.solve(
            frames["openarm_body_link0"], frames["openarm_left_hand"]
        )

    def camera_mount(self, goal):
        from scipy.spatial.transform import Rotation

        q = self.joints()
        q[:7] = goal
        wrist = self.hand(q)
        centre = wrist[:3, 3] + np.array([-0.037, -0.035, 0.026])
        point = np.array([0.185, -0.162, 0.217])
        look = point - centre
        look /= np.linalg.norm(look)
        right = np.cross(look, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        pose = np.eye(4)
        pose[:3, :3] = np.column_stack([right, np.cross(look, right), look])
        pose[:3, 3] = centre
        # Validate the mount once, then preserve the same transform in all views.
        Rotation.from_matrix(pose[:3, :3])
        self.mount = np.linalg.solve(wrist, pose)
        (self.folder / "wrist-mount.json").write_text(json.dumps(self.mount.tolist()))

    def wrist_render(self):
        if self.mount is not None:
            pose = self.hand(self.joints()) @ self.mount
            self.t.side.set_world_pose(
                position=pose[:3, 3],
                orientation=self.lab.quat(pose[:3, :3]),
                camera_axes="ros",
            )
            self.avatar_pose = pose
        return self.render()

    def emit(self):
        t, cv2 = self.t, self.lab.cv2
        q = self.joints()
        row = {"tick": t.tick, "phase": t.phase, "bag": t.bag + 1, "q": q.tolist()}
        if t.tick % 24 == 1:
            eye = t.chest.get_rgba()[:, :, :3]
            wrist = t.side.get_rgba()[:, :, :3]
            self.frame += 1
            name = f"frames/{self.frame:04d}.npz"
            temp = self.keyframes / ".frame.npz"
            chest_jpg = cv2.imencode(
                ".jpg", eye[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 78]
            )[1]
            wrist_jpg = cv2.imencode(
                ".jpg", wrist[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 78]
            )[1]
            np.savez(
                temp,
                chest=chest_jpg,
                wrist=wrist_jpg,
                tick=t.tick,
                wrist_pose=self.avatar_pose,
            )
            temp.rename(self.folder / name)
            row["image"] = name
            if self.mount is not None and t.tick - self.score_tick >= 120:
                self.last_score = self.score()
                self.score_tick = t.tick
            row["wrist_print_matches"] = self.last_score
            # At most one request is outstanding. RGB and the independent
            # assessment depth come from this render and are saved separately.
            if t.tick - self.last_probe >= 120:
                prev = self.folder / f"sample-{self.previous_probe:03d}.json"
                if not self.previous_probe or prev.is_file():
                    path, loaded = self.proposal or (
                        np.tile(q[7:15], (2, 1)),
                        self.loaded,
                    )
                    self.submit(q, eye, path, loaded)
        self.telemetry.write(json.dumps(row) + "\n")

    def submit(self, q, rgb, path, loaded, *, observer=False):
        # Both RGBs and the wrist extrinsic must describe this exposure. A phase
        # boundary can fall between ordinary video renders, so refresh here.
        for _ in range(3):
            self.wrist_render()
        q = self.joints()
        rgb = self.t.chest.get_rgba()[:, :, :3].copy()
        wrist = self.t.side.get_rgba()[:, :, :3].copy()
        self.previous_probe += 1
        self.last_probe = self.t.tick
        self.gate.seq = self.previous_probe
        stem = f"sample-{self.previous_probe:03d}"
        # The bridge only receives the standardized sample. Even the
        # ground-truth audit app never changes or acknowledges a decision.
        temp = self.folder / ".sample.npz"
        if observer and self.t.phase == "repair_backing":
            # The drive retains its loaded preload. Collision geometry uses the
            # measured finger position, with the packet between the pads.
            path = path.copy()
            path[:, 7] = q[14]
        audit_data = {}
        depth = self.t.axial_depth[self.t.chest.prim_path].get_data()
        if depth is not None:
            metric = np.rint(np.clip(np.nan_to_num(depth, posinf=0.0), 0, 1.5) * 1000)
            audit_data["depth_mm"] = metric.astype("<u2")
        held_source = getattr(self.t.film_observer, "last_held_fit", None)
        if loaded and held_source is not None and self.gate.mode == "dual-audit":
            # Offline ground truth for measuring the RGB collision envelope.
            # This separate archive is never used by the bridge or player.
            packet = self.t.packets[self.t.bag]
            audit_data.update(
                payload_boundary_m=packet.asset.boundary(*packet.state()),
                payload_tick=self.t.tick,
                payload_id=self.t.bag + 1,
            )
        if audit_data:
            audit = self.folder / "audit"
            audit.mkdir(exist_ok=True)
            np.savez_compressed(audit / f"{stem}.npz", **audit_data)
        provenance = (
            {
                "source_tick": int(held_source["source_tick"]),
                "source_rgb_array_sha256": list(held_source["source_rgb_array_sha256"]),
                "source_rgb_pose": np.asarray(held_source["source_rgb_pose"]).tolist(),
                "source_tool_pose": np.asarray(
                    held_source["source_tool_pose"]
                ).tolist(),
            }
            if held_source is not None
            else {}
        )
        np.savez_compressed(
            temp,
            q=q,
            phase=str(self.t.phase),
            held_source_json=json.dumps(provenance, allow_nan=False),
            path=path,
            loaded=loaded,
            held_transform=np.asarray(self.t.tool_from_film)
            if loaded and self.t.tool_from_film is not None
            else [],
            world_objects_json=json.dumps(
                self.t.film_observer.world_objects()
                if callable(getattr(self.t.film_observer, "world_objects", None))
                else []
            ),
            rgb=rgb,
            wrist_rgb=wrist,
            chest_K=self.t.chest.get_intrinsics_matrix(),
            wrist_K=self.t.side.get_intrinsics_matrix(),
            chest_pose=np.asarray(self.t.fixture["chest_base_from_optical"]),
            wrist_pose=self.avatar_pose.copy(),
            camera_stamps_ns=np.full(
                2,
                1_000_000_000 + round(self.last_probe * 1e9 / self.lab.HZ),
                dtype=np.int64,
            ),
            exposure_monotonic_ns=time.monotonic_ns(),
            tick=self.last_probe,
            seq=self.previous_probe,
            observer_request=observer,
            observer_scan=observer
            and (
                bool(getattr(self, "force_scan", False))
                or self.last_score is None
                or self.last_score < max(8, self.selected_score * 0.5)
            ),
            observer_nominal=np.asarray(self.plan["nominal"]) if observer else [],
            observer_mount=self.mount if self.mount is not None else [],
            observer_target=getattr(self, "observer_target", []),
            observer_pointing=bool(getattr(self, "pointing", False)),
        )
        temp.rename(self.folder / (stem + ".npz"))

    def stepped(self):
        self.step()
        if self.t.tick % 24 == 1:
            self.emit()

    def move(self, path):
        t = self.t
        # Verified joint-space linear segments with a rest-to-rest blend.
        for a, b in itertools.pairwise(path):
            duration = max(0.7, float(np.max(abs(b - a))) * 3.0)
            count = int(np.ceil(duration * self.lab.HZ))
            for i in range(1, count + 1):
                u = i / count
                smooth = u**3 * (10 - 15 * u + 6 * u * u)
                t.q[t.li] = a + smooth * (b - a)
                t.step()
        t.hold(0.30)

    def score(self):
        if getattr(self, "target_prior", None) is not None:
            from active.vision import CORNERS
            from pouch_rgb import ShelfPrint

            prior = self.target_prior
            outline = (CORNERS * [0.020, 0.059, 0.084]) @ prior[:3, :3].T + prior[:3, 3]
            if not hasattr(self, "target_print"):
                self.target_print = ShelfPrint()
            estimate = self.target_print.camera_estimate(
                self.t.side.get_rgba()[:, :, :3],
                self.t.side.get_intrinsics_matrix().astype(float),
                self.avatar_pose,
                outline,
                prior[:3, 3],
                prior[:3, :3],
            )
            return 0 if estimate is None else estimate[2]
        from visual_pouch import FilmObserver

        if not hasattr(self, "print_observer"):
            self.print_observer = FilmObserver()
        rgb = self.t.side.get_rgba()[:, :, :3]
        gray = self.lab.cv2.cvtColor(rgb, self.lab.cv2.COLOR_RGB2GRAY)
        _kp, desc = self.print_observer.sift.detectAndCompute(gray, None)
        if desc is None:
            return 0
        _, ref = self.print_observer.templates[1]
        return sum(
            1
            for pair in self.print_observer.matcher.knnMatch(desc, ref, k=2)
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance
        )

    def approve_views(self, mount=None):
        file = self.folder / "left-views.json"
        deadline = time.monotonic() + 120
        while not file.is_file():
            if time.monotonic() > deadline or (self.folder / "error.txt").exists():
                raise RuntimeError("No locally checked left arm views")
            time.sleep(0.04)
        self.plan = json.loads(file.read_text())
        if self.plan.get("fixed_shelf"):
            if len(self.plan["paths"]) != 1:
                raise RuntimeError("Raised shelf observation unavailable")
        elif len(self.plan["paths"]) < 2:
            raise RuntimeError("Fewer than two collision-checked wrist viewpoints")
        if mount is None:
            self.camera_mount(np.asarray(self.plan["nominal"]))
        else:
            self.mount = np.asarray(mount, float)
            if (
                self.mount.shape != (4, 4)
                or not np.isfinite(self.mount).all()
                or not np.allclose(self.mount[3], [0, 0, 0, 1])
                or not np.allclose(
                    self.mount[:3, :3].T @ self.mount[:3, :3], np.eye(3), atol=1e-6
                )
                or not np.isclose(np.linalg.det(self.mount[:3, :3]), 1.0)
            ):
                raise ValueError("Invalid simulated wrist mount")
            (self.folder / "wrist-mount.json").write_text(
                json.dumps(self.mount.tolist())
            )
        self.t.world.render = self.wrist_render

    def observe(self, plan=None):
        t = self.t
        plan = self.plan if plan is None else plan
        results = []
        before_phase = t.phase
        t.phase = "left_view_search"
        origin = self.joints()[:7]
        for path in plan["paths"]:
            path = np.asarray(path)
            if np.max(abs(path[0] - self.joints()[:7])) > 0.025:
                raise ValueError("Left encoder has left the planned start")
            self.move(path)
            score = self.score()
            results.append((score, path))
            if plan.get("fixed_shelf"):
                break
            home = path[::-1].copy()
            self.move(home)
        score, path = max(results, key=lambda entry: entry[0])
        t.phase = "left_view_selected"
        if not plan.get("fixed_shelf"):
            self.move(path)
        used = self.joints()
        lift = float(self.hand(used)[2, 3] - self.hand(np.r_[origin, used[7:]])[2, 3])
        self.selected_score = score
        self.views.append(
            {
                "tick": t.tick,
                "bag": t.bag + 1,
                "score": score,
                "scores": [r[0] for r in results],
                "lift_m": lift,
                "q": used[:7].tolist(),
                "optical_pose": self.avatar_pose.tolist(),
                "next_phase": before_phase,
                "right_path_checks": plan.get("right_path_checks"),
            }
        )
        t.phase = before_phase

    def prepare_phase(self, phase, path, grip, *, loaded=None):
        """Recheck an upcoming transit while the right hand holds measured joints."""
        t = self.t
        if phase == "repair_backing" and not np.allclose(
            t.q[t.grip], grip, atol=1e-6, rtol=0
        ):
            raise ValueError("Backing correction would change the grip drive target")
        t.phase = phase
        t.q[t.ri] = t.robot.get_joint_positions()[t.ri]
        t.hold(0.30)
        pending = self.folder / f"sample-{self.previous_probe:03d}.json"
        deadline = time.monotonic() + 120
        while self.previous_probe and not pending.is_file():
            if time.monotonic() > deadline or (self.folder / "error.txt").exists():
                raise RuntimeError(
                    "Observer could not finish the preceding model probe"
                )
            time.sleep(0.04)
        q = self.joints()
        curve = self.lab.reference(path)
        points = transit_samples(curve, grip)
        loaded = phase == "carry" if loaded is None else loaded
        self.last_score = self.score()
        self.submit(q, t.chest.get_rgba()[:, :, :3], points, loaded, observer=True)
        answer = self.folder / f"left-views-{self.previous_probe:03d}.json"
        deadline = time.monotonic() + 120
        while not answer.is_file():
            if time.monotonic() > deadline or (self.folder / "error.txt").exists():
                raise RuntimeError("No checked observer posture for the next transit")
            time.sleep(0.04)
        plan = json.loads(answer.read_text())
        if not plan["paths"]:
            raise RuntimeError(
                "No raised observer view clears the next right-arm route: "
                + "; ".join(plan.get("rejected", ["No checked candidate"]))
            )
        if plan.get("keep_current"):
            self.views.append(
                {
                    "tick": t.tick,
                    "bag": t.bag + 1,
                    "retained": True,
                    "next_phase": phase,
                    "score": self.last_score,
                    "q": q[:7].tolist(),
                    "lift_m": 0.0,
                    "right_path_checks": plan["right_path_checks"],
                }
            )
        elif getattr(self, "pointing", False):
            self.move(np.asarray(plan["paths"][0]))
            self.views.append(
                {
                    "tick": t.tick,
                    "bag": t.bag + 1,
                    "pointing": True,
                    "next_phase": phase,
                    "q": self.joints()[:7].tolist(),
                    "target": self.observer_target.tolist(),
                    "lift_m": 0.0,
                    "right_path_checks": plan["right_path_checks"],
                }
            )
        else:
            self.observe(plan)
        return plan

    def record_support_recovery(self, event):
        """Persist corrections beside the RGB exposures that motivated them."""
        event = dict(event, tick=int(self.t.tick), bag=int(self.t.bag) + 1)
        observer = self.t.film_observer
        source = getattr(observer, "last_held_fit", None)
        if source is not None:
            event.update(
                source_tick=source["source_tick"],
                source_rgb_array_sha256=source["source_rgb_array_sha256"],
            )
        observer.events.append(event)
        with (self.folder / "support-recovery.jsonl").open("a") as log:
            log.write(json.dumps(event, allow_nan=False) + "\n")

    def ensure_rgb_view(self, prior_matrix, phase, loaded):
        """Keep the tracked pouch near the wrist image centre at rest waypoints."""
        target = np.asarray(prior_matrix)[:3, 3]
        optical = (target - self.avatar_pose[:3, 3]) @ self.avatar_pose[:3, :3]
        if optical[2] > 0.14 and np.linalg.norm(optical[:2]) < optical[2] * np.tan(
            np.deg2rad(12)
        ):
            return True
        self.pointing = True
        try:
            return self.request_rgb_view(prior_matrix, phase, 0, loaded)
        except RuntimeError as exc:
            self.views.append(
                {
                    "tick": self.t.tick,
                    "bag": self.t.bag + 1,
                    "next_phase": phase,
                    "pointing_rejected": str(exc),
                    "lift_m": 0.0,
                }
            )
            return False
        finally:
            self.pointing = False

    def request_rgb_view(self, prior_matrix, phase, attempt, loaded):
        """Retain the right arm and actively re-aim a checked left camera pose."""
        self.target_prior = np.asarray(prior_matrix).copy()
        self.observer_target = self.target_prior[:3, 3].copy()
        self.force_scan = True
        try:
            q = self.joints()
            # Acquisition can raise or aim the left wrist with the right arm
            # stationary. The scoped right-arm repair applies only to the
            # subsequent, validated translation.
            planning_phase = "observe_backing" if phase == "repair_backing" else phase
            self.prepare_phase(
                planning_phase, np.tile(q[7:14], (2, 1)), q[14], loaded=loaded
            )
        finally:
            self.force_scan = False
        return True

    def install(self):
        self.t.step = self.stepped
        saved = self.lab.phases
        reference = self.lab.reference

        def monitored(*args, **kwargs):
            recovery = None
            brace_count = 0
            if kwargs.get("supported") and callable(kwargs.get("measured_joints")):
                from sim3d.support_recovery import SupportRecovery

                recovery = SupportRecovery(
                    args[1],
                    args[6],
                    kwargs["measured_joints"],
                    lambda path, grip: self.prepare_phase(
                        "repair_backing", path, grip, loaded=True
                    ),
                    self.record_support_recovery,
                )
            for phase, path, grip, seconds in saved(*args, **kwargs):
                if phase == "approach":
                    sync = getattr(self.t.film_observer, "_sync_bag", None)
                    if callable(sync):
                        sync()
                if phase == "lift":
                    self.loaded = True
                elif phase == "withdraw":
                    self.loaded = False
                self.proposal = None
                if phase in ("approach", "carry", "return_wrist"):
                    self.prepare_phase(phase, path, grip)
                if phase == "carry":
                    curve = reference(path)
                    self.proposal = (
                        np.array(
                            [np.r_[curve(u), grip] for u in np.linspace(0.0, 1.0, 31)]
                        ),
                        True,
                    )
                # The pinned generator assigns qb from its own path after its
                # yield resumes. Keep the already-executed player copy separate
                # so a checked corrective endpoint can update that continuation.
                repairable = recovery is not None and phase in (
                    "brace_before_open",
                    "correct_bottom",
                )
                yield phase, path.copy() if repairable else path, grip, seconds
                if phase == "brace_before_open":
                    brace_count += 1
                if repairable and (brace_count >= 2 or phase == "correct_bottom"):
                    self.proposal = None
                    # Carry over the active drive target from the completed
                    # phase. The generator's nominal grip can differ.
                    preload = float(self.t.q[self.t.grip[0]])
                    for corrective in recovery.after(path, preload):
                        _, route, width, _ = corrective
                        self.proposal = (transit_samples(reference(route), width), True)
                        yield corrective
                        self.proposal = None
            self.proposal = None

        self.lab.phases = monitored

    def close(self):
        self.telemetry.close()
