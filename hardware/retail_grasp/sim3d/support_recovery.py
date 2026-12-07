"""Bounded RGB backing correction around the unmodified study generator.

The caller supplies RGB-only ``surface``, measured joints and an isolated
collision checker. This module neither executes joints nor changes the allowed
collision matrix. A successful check is required before each yielded movement.
"""

import numpy as np
from sim3d.placement_support import backing_report

TARGET_GAP_M = 0.002
MAX_STEP_M = 0.002
MAX_STEPS = 3
MAX_TOTAL_M = 0.006


def measured_q(read):
    q = np.asarray(read(), float)
    if q.shape != (7,) or not np.isfinite(q).all():
        raise ValueError("Backing recovery needs seven finite measured joints")
    return q.copy()


def correction_path(arm, q, outline, normal, offset):
    """Keep orientation and deck height while closing a measured backing gap.

    A tilted previous pouch supplies its horizontal normal projection. Scaling
    by that projection's squared norm preserves the requested normal advance,
    while the Euclidean step is capped at 2 mm. No vertical pressure is added.
    """
    report = backing_report(outline, normal, offset)
    if report["backing_ready"]:
        return None, report
    normal = np.asarray(normal, float)
    horizontal = normal.copy()
    horizontal[2] = 0.0
    length = np.linalg.norm(horizontal)
    if length < 0.5:
        raise ValueError("Backing recovery requires a predominantly vertical support")
    failures = []
    for step in (MAX_STEP_M, MAX_STEP_M / 2, MAX_STEP_M / 4):
        advance = min(report["backing_gap_m"] - TARGET_GAP_M, step * length)
        delta = advance * horizontal / length**2
        try:
            path, error_m, error_rad = _ik_path(arm, q, delta)
        except ValueError as exc:
            failures.append(
                {"step_m": float(np.linalg.norm(delta)), "reason": str(exc)}
            )
            continue
        report.update(
            target_gap_m=TARGET_GAP_M,
            translation_m=delta.tolist(),
            translation_length_m=float(np.linalg.norm(delta)),
            maximum_ik_position_error_m=error_m,
            maximum_ik_orientation_error_rad=error_rad,
            ik_step_backoff=failures,
            orientation_preserved_within_rad=float(np.deg2rad(0.2)),
            depth_used=False,
        )
        return path, report
    raise ValueError(
        "Backing recovery IK cannot preserve the measured pose: " + str(failures)
    )


def _ik_path(arm, q, delta):
    start = arm.fk(q)
    path = [np.asarray(q, float).copy()]
    errors_m, errors_rad = [], []
    # IK errors are checked independently; native Arm.ik itself returns even
    # when its least-squares solver has not reached the requested transform.
    for fraction in np.linspace(0.0, 1.0, 5)[1:]:
        target = start[:3, 3] + fraction * delta
        goal = np.asarray(arm.ik(target, start[:3, :3], path[-1]), float)
        if goal.shape != (7,) or not np.isfinite(goal).all():
            raise ValueError("Backing recovery IK returned invalid joints")
        if np.any(goal < arm.lower) or np.any(goal > arm.upper):
            raise ValueError("Backing recovery IK exceeds joint limits")
        actual = arm.fk(goal)
        distance = float(np.linalg.norm(actual[:3, 3] - target))
        cosine = (np.trace(actual[:3, :3] @ start[:3, :3].T) - 1.0) / 2.0
        angle = float(np.arccos(np.clip(cosine, -1.0, 1.0)))
        if distance > 0.0003 or angle > np.deg2rad(0.2):
            raise ValueError("Backing recovery IK cannot preserve the measured pose")
        if np.max(np.abs(goal - path[-1])) > 0.05:
            raise ValueError("Backing recovery IK has a discontinuous joint branch")
        path.append(goal)
        errors_m.append(distance)
        errors_rad.append(angle)
    return np.asarray(path), max(errors_m), max(errors_rad)


class SupportRecovery:
    """One bounded budget per packet, shared across any bottom corrections.

    The native rollout is suspended at a yield and assigns ``qb = path[-1]``
    when it resumes. Its original array must therefore remain unexecuted by the
    outer player (yield a copy), then receive the measured corrected endpoint.
    This explicit continuation contract keeps open/withdraw at the new pose;
    it does not mutate generator locals or replace any pinned source.
    """

    def __init__(self, arm, surface, read_joints, check, record):
        self.arm, self.surface, self.read = arm, surface, read_joints
        self.check, self.record = check, record
        self.steps, self.distance = 0, 0.0

    def after(self, native_path, grip):
        if (
            not isinstance(native_path, np.ndarray)
            or native_path.ndim != 2
            or native_path.shape[1] != 7
            or not np.issubdtype(native_path.dtype, np.floating)
            or not native_path.flags.writeable
        ):
            raise ValueError("Native backing continuation is not a writable joint path")
        moved = False
        while True:
            outline, _, attitude, normal, offset, deck, _ = self.surface(
                "repair_backing"
            )
            report = backing_report(outline, normal, offset)
            bottom_gap = float(np.min(np.asarray(outline)[:, 2]) - deck)
            report.update(
                event="backing_recovery_observation",
                attempt=self.steps,
                bottom_gap_m=bottom_gap,
                total_translation_m=self.distance,
            )
            self.record(report)
            # Let the pinned bottom-correction loop finish vertical alignment.
            # Its unchanged verify_bottom gate still forbids unsupported release.
            if abs(bottom_gap) > 0.0055 or attitude[2, 2] <= 0.65:
                if moved:
                    native_path[-1] = measured_q(self.read)
                return
            if report["backing_ready"]:
                if moved:
                    native_path[-1] = measured_q(self.read)
                return
            if self.steps >= MAX_STEPS or self.distance >= MAX_TOTAL_M - 1e-9:
                raise ValueError(
                    f"RGB backing recovery exhausted {self.steps} checked steps: "
                    f"gap {1000 * report['backing_gap_m']:.1f} mm; pouch remains held"
                )
            q = measured_q(self.read)
            path, proposed = correction_path(self.arm, q, outline, normal, offset)
            if self.distance + proposed["translation_length_m"] > MAX_TOTAL_M + 1e-9:
                raise ValueError("RGB backing recovery exceeds its translation budget")
            try:
                validation = self.check(path, grip)
                after_check = measured_q(self.read)
                shift = np.linalg.norm(
                    self.arm.fk(after_check)[:3, 3] - self.arm.fk(q)[:3, 3]
                )
                if np.max(np.abs(after_check - q)) > 0.010 or shift > 0.0005:
                    raise ValueError("Backing start moved after collision validation")
            except (RuntimeError, ValueError) as exc:
                self.record(
                    dict(proposed, event="backing_recovery_blocked", reason=str(exc))
                )
                raise
            self.record(
                dict(
                    proposed,
                    event="backing_recovery_checked",
                    attempt=self.steps + 1,
                    path=path.tolist(),
                    duration_s=0.65,
                    validation=validation,
                )
            )
            yield "repair_backing", path, grip, 0.65
            self.steps += 1
            self.distance += proposed["translation_length_m"]
            native_path[-1] = measured_q(self.read)
            moved = True
            self.record(
                {
                    "event": "backing_recovery_continuation",
                    "attempt": self.steps,
                    "native_endpoint": native_path[-1].tolist(),
                    "measured_endpoint": True,
                }
            )
            # A fresh surface call follows each executed step. Do not infer
            # physical pouch displacement from an IK endpoint alone.
