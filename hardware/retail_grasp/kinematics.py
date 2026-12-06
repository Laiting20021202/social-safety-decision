"""Forward kinematics of the live native URDF, shared by the release gate and RViz."""
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation


def transform(element):
    matrix = np.eye(4)
    if element is not None:
        matrix[:3, 3] = np.fromstring(element.get('xyz', '0 0 0'), sep=' ')
        matrix[:3, :3] = Rotation.from_euler('xyz', np.fromstring(element.get('rpy', '0 0 0'), sep=' ')).as_matrix()
    return matrix


class Model:
    def __init__(self, xml):
        root = ElementTree.fromstring(xml)
        children = {}
        for j in root.findall('joint'):
            children.setdefault(j.find('parent').get('link'), []).append(j)
        self.chain = []
        def visit(parent):
            for j in children.get(parent, []):
                child = j.find('child').get('link')
                axis = j.find('axis')
                self.chain.append((parent, child, j.get('name'), j.get('type'), transform(j.find('origin')),
                                   np.fromstring(axis.get('xyz'), sep=' ') if axis is not None else None, j.find('mimic')))
                visit(child)
        visit('world')
        self.visuals = []
        for link in root.findall('link'):
            for visual in link.findall('visual'):
                mesh = visual.find('geometry/mesh')
                if mesh is not None:
                    self.visuals.append((link.get('name'), transform(visual.find('origin')),
                                         mesh.get('filename'), np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')))

    def frames(self, positions):
        frames = {'world': np.eye(4)}
        for parent, child, name, kind, origin, axis, mimic in self.chain:
            frame = frames[parent] @ origin
            if kind != 'fixed':
                q = (positions[mimic.get('joint')] * float(mimic.get('multiplier', '1')) + float(mimic.get('offset', '0'))
                     if mimic is not None else positions[name])
                if kind == 'prismatic':
                    frame[:3, 3] += frame[:3, :3] @ (axis * q)
                else:
                    frame[:3, :3] = frame[:3, :3] @ Rotation.from_rotvec(axis * q).as_matrix()
            frames[child] = frame
        return frames


def tip_error(frame, desired):
    translation = float(np.linalg.norm(frame[:3, 3] - desired[:3, 3]))
    angle = float(Rotation.from_matrix(desired[:3, :3].T @ frame[:3, :3]).magnitude())
    return translation, angle


class ToolCorrection:
    """Small bounded right-arm IK steps at a stationary precision waypoint."""
    def __init__(self):
        self.previous = {}

    @staticmethod
    def residual(goal, current):
        # Both the angular and translational increments use world axes.
        rotation = Rotation.from_matrix(goal[:3, :3] @ current[:3, :3].T).as_rotvec()
        return np.r_[goal[:3, 3] - current[:3, 3], .14 * rotation]

    def step(self, tip, goal, target, actual, prior, limits, joint_tol, step_limit, lead_limit):
        from scipy.optimize import lsq_linear
        q = np.asarray(actual, dtype=float)
        nominal = np.asarray(target)[7:14]
        measured = q[7:14]
        lower, upper = np.asarray(limits[7:14]).T
        command = np.clip(nominal + prior[7:14], lower, upper)
        # Leave some joint-error margin for encoder noise and the dwell check.
        lo = np.maximum.reduce((lower-command, measured-lead_limit-command, nominal-lead_limit-command,
                                nominal-.95*joint_tol-measured, np.full(7, -step_limit)))
        hi = np.minimum.reduce((upper-command, measured+lead_limit-command, nominal+lead_limit-command,
                                nominal+.95*joint_tol-measured, np.full(7, step_limit)))
        for index, (old_position, issued) in self.previous.items():
            if abs(issued) >= .0015 and np.sign(issued)*(measured[index] - old_position) < min(.0015, .35*abs(issued)):
                if issued > 0.:
                    hi[index] = min(hi[index], 0.)
                else:
                    lo[index] = max(lo[index], 0.)
        active = hi - lo > 1e-7
        if not np.any(active):
            return prior
        current = tip(q)
        error = self.residual(goal, current)
        columns = []
        for index in np.flatnonzero(active):
            probe = q.copy()
            probe[7+index] += 1e-5
            columns.append(self.residual(tip(probe), current) / 1e-5)
        jacobian = np.column_stack(columns)
        # Damping limits redundant joint motion near the straight elbow.
        matrix = np.vstack((jacobian, .035*np.eye(len(columns))))
        rhs = np.r_[.88*error, np.zeros(len(columns))]
        step = np.zeros(7)
        step[active] = lsq_linear(matrix, rhs, bounds=(lo[active], hi[active])).x
        proposed = q.copy()
        proposed[7:14] += step
        if max(abs(step)) < .0004 or np.linalg.norm(self.residual(goal, tip(proposed))) >= np.linalg.norm(error):
            return prior
        for i in np.flatnonzero(abs(step) >= .0015):
            self.previous[i] = measured[i], step[i]
        result = list(prior)
        result[7:14] = (command + step - nominal).tolist()
        return result
