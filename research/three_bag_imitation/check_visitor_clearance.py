"""Independent robot-to-visitor mesh distances along recorded simulation steps."""
import argparse
import json
from pathlib import Path

import numpy as np
from validate import Geometry


def measure(folder, urdf, description, seed):
    geometry = Geometry(folder,robot_file=urdf,description=description,
                        hand_file=folder/'visitor-asset/hand_geometry.npz')
    with np.load(folder/f'seed-{seed}-visitor.npz',allow_pickle=False) as archive:
        samples = archive['samples']
        names = ['tick','hand_x','hand_y','hand_z',*archive['names']]
        hz = int(archive['hz'])
    if not len(samples) or not np.all(np.diff(samples[:,0])==1):
        raise ValueError('missing physics samples')
    minimum = (float('inf'),None,None)
    for sample in samples:
        gap,link = geometry.distances(dict(zip(names,sample)))
        if gap<minimum[0]:
            minimum = (gap,link,int(sample[0]))
    return dict(samples=len(samples),physics_hz=hz,minimum_surface_distance_m=minimum[0],
                closest_link=minimum[1],closest_tick=minimum[2])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('urdf',type=Path)
    parser.add_argument('description',type=Path)
    parser.add_argument('seed',type=int)
    a = parser.parse_args()
    print(json.dumps(measure(a.folder,a.urdf,a.description,a.seed),allow_nan=False))
