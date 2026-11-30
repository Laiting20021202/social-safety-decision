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
