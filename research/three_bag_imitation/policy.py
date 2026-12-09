"""Task-conditioned movement primitives in the OpenArm encoder convention (metres, radians)."""

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ARM = [f"openarm_right_joint{i}" for i in range(1, 8)]
FINGER = "openarm_right_finger_joint1"
TIP = "openarm_right_fingertip_center"


def basis(phase, centres):
    a = np.exp(
        -0.5
        * ((np.atleast_1d(phase)[:, None] - centres) / (1.15 / (len(centres) - 1))) ** 2
    )
    return a / a.sum(axis=1, keepdims=True)


def smooth(phase):
    s = np.clip(phase, 0.0, 1.0)
    return s**3 * (10.0 + s * (-15.0 + 6.0 * s))


class Arm:
    def __init__(self, urdf):
        nodes = ET.fromstring(Path(urdf).read_text()).findall("joint")
        parents = {j.find("child").get("link"): j for j in nodes}
        chain, name = [], TIP
        while name != "openarm_body_link0":
            joint = parents[name]
            chain.append(joint)
            name = joint.find("parent").get("link")
        self.parts, lower, upper = [], [], []
        for j in reversed(chain):
            origin = j.find("origin")
            tf = np.eye(4)
            if origin is not None:
                tf[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                tf[:3, :3] = Rotation.from_euler(
                    "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                ).as_matrix()
            axis = None
            if j.get("type") == "revolute":
                if j.get("name") != ARM[len(lower)]:
                    raise ValueError("Unexpected right-arm joint order")
                axis = np.fromstring(j.find("axis").get("xyz"), sep=" ")
                lower.append(float(j.find("limit").get("lower")))
                upper.append(float(j.find("limit").get("upper")))
            self.parts.append((tf, axis))
        self.lower, self.upper = np.array(lower), np.array(upper)

    def fk(self, q, jacobian=False):
        T, columns = np.eye(4), []
        for origin, axis in self.parts:
            T = T @ origin
            if axis is not None:
                index = len(columns)
                columns.append((T[:3, :3] @ axis, T[:3, 3].copy()))
                T[:3, :3] = (
                    T[:3, :3] @ Rotation.from_rotvec(axis * q[index]).as_matrix()
                )
        if not jacobian:
            return T
        axes, pivots = map(np.asarray, zip(*columns))
        return T, np.vstack([np.cross(axes, T[:3, 3] - pivots).T, axes.T])

    def ik(self, xyz, rotation, seed):
        # A weak posture residual resolves the seventh degree of freedom.
        def residual(q):
            pose = self.fk(q)
            return np.r_[
                pose[:3, 3] - xyz,
                0.10 * Rotation.from_matrix(pose[:3, :3] @ rotation.T).as_rotvec(),
                0.0008 * (q - seed),
            ]

        def jac(q):
            pose, J = self.fk(q, True)
            v = Rotation.from_matrix(pose[:3, :3] @ rotation.T).as_rotvec()
            a = np.linalg.norm(v)
            skew = np.array(
                [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]]
            )
            coeff = (1 - a / (2 * np.tan(a / 2))) / a**2 if a > 1e-4 else 1 / 12
            J[3:] = 0.10 * (np.eye(3) - 0.5 * skew + coeff * skew @ skew) @ J[3:]
            return np.vstack([J, np.eye(7) * 0.0008])

        seed = np.clip(seed, self.lower + 1e-7, self.upper - 1e-7)
        res = least_squares(
            residual, seed, jac=jac, bounds=(self.lower, self.upper), max_nfev=65
        )
        return res.x


class Policy:
    """Portable BC model. Inputs are phase, measured poses in the robot base and joints."""

    def __init__(self, checkpoint):
        with np.load(checkpoint, allow_pickle=False) as f:
            version = int(f["format"])
            if version not in (1,2) or list(f["joint_names"]) != ARM + [FINGER]:
                raise ValueError("Incompatible policy checkpoint")
            self.return_clearance = 0.
            if version == 2:
                import hashlib
                import empty_return
                digest = hashlib.sha256(Path(empty_return.__file__).read_bytes()).hexdigest()
                if str(f['empty_return_code_sha256']) != digest or float(f['empty_return_clearance_m']) != .014:
                    raise ValueError("Incompatible V10 open-hand return geometry")
                self.return_clearance = float(f['empty_return_clearance_m'])
            self.centres, self.weights = f["centres"], f["weights"]
            self.start_q, self.left_q = f["start_q"], f["left_q"]

    def learned(self, kind, phase):
        return (
            basis(phase, self.centres) @ self.weights[("carry", "return").index(kind)]
        )

    def motion(self, arm, kind, qa, qb, samples=45):
        # Warp the demonstrated joint path to both observed endpoints. Sampling in
        # arc length removes hand-guiding pauses while preserving the learned shape.
        u = np.linspace(0.0, 1.0, samples)
        raw = self.learned(kind, u)[:, :7]
        path = raw + (1 - u[:, None]) * (qa - raw[0]) + u[:, None] * (qb - raw[-1])
        path = np.clip(path, arm.lower, arm.upper)
        if kind == 'return' and self.return_clearance:
            from empty_return import protect
            return protect(arm,path,self.return_clearance)
        return path
