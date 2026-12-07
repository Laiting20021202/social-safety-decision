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
                    path, loaded = self.proposal or (np.tile(q[7:15], (2, 1)), False)
                    self.submit(q, eye, path, loaded)
        self.telemetry.write(json.dumps(row) + "\n")

    def submit(self, q, rgb, path, loaded, *, observer=False):
        self.previous_probe += 1
        self.last_probe = self.t.tick
        self.gate.seq = self.previous_probe
        stem = f"sample-{self.previous_probe:03d}"
        # The bridge only receives the standardized sample. Even the
        # ground-truth audit app never changes or acknowledges a decision.
        temp = self.folder / ".sample.npz"
        depth = self.t.axial_depth[self.t.chest.prim_path].get_data()
        if depth is not None:
            audit = self.folder / "audit"
            audit.mkdir(exist_ok=True)
            metric = np.rint(np.clip(np.nan_to_num(depth, posinf=0.0), 0, 1.5) * 1000)
            np.savez_compressed(audit / f"{stem}.npz", depth_mm=metric.astype("<u2"))
        np.savez(
            temp,
            q=q,
            path=path,
            loaded=loaded,
            rgb=rgb,
            tick=self.last_probe,
            seq=self.previous_probe,
            observer_request=observer,
            observer_scan=observer
            and (
                self.last_score is None
                or self.last_score < max(8, self.selected_score * 0.5)
            ),
            observer_nominal=np.asarray(self.plan["nominal"]) if observer else [],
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

    def approve_views(self):
        file = self.folder / "left-views.json"
        deadline = time.monotonic() + 120
        while not file.is_file():
            if time.monotonic() > deadline or (self.folder / "error.txt").exists():
                raise RuntimeError("No locally checked left arm views")
            time.sleep(0.04)
        self.plan = json.loads(file.read_text())
        if len(self.plan["paths"]) < 2:
            raise RuntimeError("Fewer than two collision-checked wrist viewpoints")
        self.camera_mount(np.asarray(self.plan["nominal"]))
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
            home = path[::-1].copy()
            self.move(home)
        score, path = max(results, key=lambda entry: entry[0])
        t.phase = "left_view_selected"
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

    def prepare_phase(self, phase, path, grip):
        """Recheck an upcoming transit while the right hand holds measured joints."""
        t = self.t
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
        loaded = phase == "carry"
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
                "No raised observer view clears the next right-arm route"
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
        else:
            self.observe(plan)

    def install(self):
        self.t.step = self.stepped
        saved = self.lab.phases
        reference = self.lab.reference

        def monitored(*args, **kwargs):
            for phase, path, grip, seconds in saved(*args, **kwargs):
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
                yield phase, path, grip, seconds
            self.proposal = None

        self.lab.phases = monitored

    def close(self):
        self.telemetry.close()
