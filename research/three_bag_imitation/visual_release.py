"""Limit the finger sweep against the visually registered supporting pouch.

jaw-clearance.json contains convex hulls derived from the installed OpenArm V10
collision meshes, expressed at zero opening in the right fingertip frame.
Original meshes copyright 2025 Enactic, Inc. See jaw-clearance-LICENSE.txt.
"""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def jaw_hulls():
    data = json.loads(Path(__file__).with_name('jaw-clearance.json').read_text())['vertices_m']
    return tuple(np.array(data[name]) for name in ('left_finger','right_finger'))


def release_width(tool, normal, front, *, maximum=.040, clearance=.006, compliant_previous=False):
    """Largest per-finger travel with clearance over the entire linear opening."""
    normal = np.asarray(normal)
    if abs(np.linalg.norm(normal)-1.)>.005 or not np.isfinite([*tool.flat,*normal,front]).all():
        raise ValueError('Missing metric shelf support')
    direction = tool[:3,:3].T @ normal
    limit = maximum
    for sign, vertices in zip((1.,-1.),jaw_hulls()):
        closed = float((vertices@direction).max()+tool[:3,3]@normal)
        room = float(front-clearance-closed)
        if room < 0 and not compliant_previous:
            raise ValueError('Closed finger lacks clearance from the support plane')
        advance = sign*direction[1]
        if advance>1.e-6:
            limit = min(limit,room/advance)
    if compliant_previous:
        # The released bag is supported on the shelf. Prefer free space, while
        # allowing the minimum unloading stroke to brush an earlier soft bag.
        return float(min(maximum, max(.019, limit)))
    if limit<.019:
        raise ValueError('Insufficient clearance to unload both fingers')
    return float(limit)


def facing_press(center, film, support, plane, deck, wrist_rotation, *, maximum_stroke=.014):
    """Place the unloaded fingertips on the front corner of a yawed pouch."""
    yaw = np.arctan2(film[1,0],film[0,0])
    if not np.deg2rad(5.) < abs(yaw) < np.deg2rad(25.) or film[0,0]<.70 or support[0]<.70:
        return None
    # Start with a narrow, unloaded gripper; both pads stay on the near
    # half of the current bag. Opening or closing occurs only at standoff.
    width = .012
    y = center[1]+np.sign(yaw)*.029
    z = deck+.083
    face = film[:,0]
    front_x = (center@face-.006-y*face[1]-z*face[2])/face[0]
    pads = np.concatenate([v+[0,sign*width,0] for sign,v in zip((1.,-1.),jaw_hulls())]) @ wrist_rotation.T
    stroke = min(maximum_stroke, float(np.clip(.75*.050*abs(np.sin(yaw)),.003,.014)))
    goal_x = front_x-np.max(pads[:,0])+stroke
    # Keep the full measured hulls in front of the preceding pack or board.
    furthest = (plane-.006-np.max(pads@support)-y*support[1]-z*support[2])/support[0]
    goal_x = min(goal_x,furthest)
    if goal_x<=front_x-np.max(pads[:,0])+.001:
        return None
    goal = np.array([goal_x,y,z])
    return goal-[.060,0,0],goal,width
