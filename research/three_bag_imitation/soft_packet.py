"""Adapter for the laboratory's seven-band, spring-linked filled cod-snack packet."""

import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from omni.physics import tensors

sys.path.insert(0, str(Path(__file__).resolve().parent / "thin_pouch"))
from laminate_body import BANDS, CENTRES, Laminate, shell_parts
from semirigid_pouch import sample_material


class Packet:
    def __init__(self, stage, index, seed, origin, rot):
        self.spec = sample_material(seed)
        self.asset = Laminate(
            stage,
            f"Pouch{index + 1}",
            self.spec,
            origin,
            Rotation.from_matrix(rot),
            shell_parts(self.spec),
        )
        self.issued = False

    def state(self):
        return self.asset.state()

    def get_world_pose(self):
        points, rot = self.state()
        return points.mean(axis=0), Rotation.from_matrix(rot[BANDS // 2]).as_quat()[
            [3, 0, 1, 2]
        ]

    def update_skin(self):
        self.asset.update_visual(*self.state())

    def rest_on_edge(self, target, table_z, edge_x, edge_y):
        # Place the actual filled shell tangent to the two physical fixture faces.
        # The tangency offset varies with sampled thickness, material shape and yaw.
        rot = target.rotation
        local = self.asset.local.copy()
        local[:, 2] += CENTRES[self.asset.band_ids]
        boundary = local @ rot.T
        z = table_z + 0.0003 - boundary[:, 2].min()
        y = target.centre[1]
        at_foam = (np.abs(boundary[:, 1] + y - edge_y) < 0.0325) & (
            boundary[:, 2] + z < table_z + 0.076
        )
        if not at_foam.any():
            raise ValueError("Presented long edge misses the receiving foam")
        x = edge_x - 0.0002 - boundary[at_foam, 0].max()
        center = np.array([x, y, z])
        self.supply(center, rot)
        return center

    def supply(self, centre, rotation):
        if self.issued:
            raise RuntimeError("Each packet may be supplied only once")
        self.asset.release_at(centre, Rotation.from_matrix(rotation))
        self.issued = True
        self.update_skin()


def connect(packets):
    physics = tensors.create_simulation_view("torch")
    physics.set_subspace_roots("/")
    for item in packets:
        item.asset.initialize(physics)
    return physics
