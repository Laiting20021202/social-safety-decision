"""Keep the open V10 hand clear of the torso between shelf release and the next pickup."""
import argparse
import hashlib
from itertools import product
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation


# Bounds from the installed V10 palm and both open fingers in the fingertip
# frame, rounded outwards. The body collision mesh ends at X=.095 and Y=-.095.
HAND = np.array(list(product((-.031,.032),(-.085,.085),(-.086,.016))))
BODY_FRONT, BODY_RIGHT = .095, -.095


def gaps(pose):
    hand = HAND @ pose[:3,:3].T + pose[:3,3]
    return np.array([hand[:,0].min() - BODY_FRONT, BODY_RIGHT - hand[:,1].max()])


def protect(arm, path, margin):
    """Displace a whole BC return in free space; keep its start/end and wrist attitudes."""
    phase = np.linspace(0.,1.,len(path))
    probes = np.linspace(0.,1.,4*(len(path)-1)+1)
    def clearance(qs):
        curve = PchipInterpolator(phase,qs,axis=0)
        return np.min([max(gaps(arm.fk(q))) for q in curve(probes)])
    if clearance(path) >= margin:
        return path
    poses = [arm.fk(q) for q in path]
    margins = np.array([gaps(p) for p in poses])
    if min(margins[0].max(),margins[-1].max()) < margin:
        raise ValueError('open-hand return endpoint lies inside the torso clearance')
    # Move frontward or outward along one continuous arc. Do not turn the
    # wrist through the body or replace a reachable endpoint with a shortcut.
    envelope = np.sin(np.pi*phase)**2
    for dx,dy in [(1.,1.),(1.,0.),(0.,1.)]:
        direction = np.array([dx,dy]) / np.hypot(dx,dy)
        required = np.full_like(margins,np.inf)
        for i in np.flatnonzero(direction):
            required[:,i] = np.maximum(0.,margin+.005-margins[:,i])/direction[i]
        required[margins.max(axis=1)>=margin+.005] = 0.
        amplitude = np.max(required[1:-1].min(axis=1)/envelope[1:-1])
        if amplitude > .15:
            continue
        offset = np.array([direction[0],-direction[1],0.])*amplitude
        candidate = [path[0]]
        for pose,q,blend in zip(poses[1:-1],path[1:-1],envelope[1:-1]):
            target = pose[:3,3]+blend*offset
            joints = arm.ik(target,pose[:3,:3],q)
            reached = arm.fk(joints)
            error = Rotation.from_matrix(reached[:3,:3].T@pose[:3,:3]).magnitude()
            if np.linalg.norm(reached[:3,3]-target) > .004 or error > .035:
                break
            candidate.append(joints)
        else:
            adjusted = np.array([*candidate,path[-1]])
            if np.abs(np.diff(adjusted,axis=0)).max() <= .28 and clearance(adjusted) >= margin:
                return adjusted
    raise ValueError('no continuous open-hand return clears the torso at its requested wrist orientation')


def add_clearance(model, destination):
    with np.load(model, allow_pickle=False) as values:
        if int(values['format']) != 1:
            raise ValueError('expected the original demonstrated RBF model')
        data = dict(values)
    data.update(format=np.array(2), empty_return_clearance_m=np.array(.014),
                empty_return_code_sha256=np.array(hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    np.savez_compressed(destination, **data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('destination',type=Path)
    args=parser.parse_args()
    add_clearance(args.model,args.destination)
