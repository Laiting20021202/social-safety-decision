"""Apply small and toppling impulses to the free seven-band pouch on the surveyed shelf."""
import json

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from shelf_stability import StandingAudit
from soft_packet import CENTRES


def evaluate(trial, directory, hz):
    packet = trial.packets[0]
    body = packet.asset
    material = body.local.copy()
    material[:,2] += CENTRES[body.band_ids]
    orientation = Rotation.from_euler('y',12.,degrees=True)
    shell = orientation.apply(material)
    center = np.array([trial.fixture['board_x_m']-shell[:,0].max()-.0003,-.135,
                       trial.fixture['deck_z_m']-shell[:,2].min()+.0005])
    rows = []
    for name,wy in [('small_nudge',-.12),('toppling_impulse',-5.2)]:
        body.release_at(center,orientation)
        for _ in range(2*hz):
            trial.world.step(render=False)
        position,_ = body.state()
        axis = np.array([0.,wy,0.])
        linear = np.cross(axis,position-position[0])
        speed = np.c_[linear,np.tile(axis,(len(position),1))]
        body.view.set_velocities(torch.as_tensor(speed,dtype=torch.float32),torch.arange(len(position),dtype=torch.int32))
        audit = StandingAudit(trial.fixture,hz)
        for tick in range(1,3*hz+1):
            trial.world.step(render=False)
            if tick%4==0:
                p,q=packet.get_world_pose()
                audit.sample(tick,1,[np.r_[p,q]])
        p,q=packet.get_world_pose()
        rows.append(dict(case=name,applied_angular_velocity_rad_s=wy,final_center_m=p.tolist(),
                         final_tilt_deg=float(np.degrees(np.arccos(np.clip(1-2*(q[1]**2+q[2]**2),-1.,1.)))),
                         **audit.report()))
    if rows[0]['falls'] or not rows[1]['falls']:
        raise RuntimeError('Shelf stability controls did not separate')
    (directory/'standing-probe.json').write_text(json.dumps(rows,indent=2)+'\n')
