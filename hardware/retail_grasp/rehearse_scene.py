"""Synthetic RGB-D observations exclusively for the network-isolated GenericSystem rehearsal."""
import json
import os
import time
from pathlib import Path

import numpy as np
from std_msgs.msg import String


def start(node, route):
    if (not node.mock or os.getenv('ROS_DOMAIN_ID')!='189' or os.getenv('ROS_LOCALHOST_ONLY')!='1' or
            any(Path('/sys/class/net',bus).exists() for bus in ('can0','can1'))):
        raise RuntimeError('simulated observations require the isolated GenericSystem fixture')
    pub=node.create_publisher(String,node.scene_topic,1)
    raised = {}
    def frame():
        stage=node.stage.split('/',1)[0]
        n=int(stage[-1])-1 if stage in ('bag1','bag2','bag3') else 0
        p=route['packets'][n]
        rot=np.asarray(p['feed_rotation'])
        h=.084+route['grasp_offset_packet_m'][2]+(.004,0.,-.004)[n]
        tip=np.asarray(p['precision']['pickup'])[:3,3]
        cap=tip+rot[:,2]*(.168-h)+np.linspace(-.02,.02,32)[:,None]*rot[:,1]
        if n not in raised and hasattr(node,'base_from_world'):
            lift = next(s for s in p['segments'] if s['name'] == 'lift')['q'][-1]
            lift_tip = node.base_from_world @ node.tip([*route['left'],*lift,.009])
            pickup = np.asarray(p['precision']['pickup'])
            tool_points = (cap-pickup[:3,3]) @ pickup[:3,:3]
            raised[n] = (tool_points @ lift_tip[:3,:3].T + lift_tip[:3,3]).tolist()
        msg=dict(stamp_ns=time.time_ns(),frame_id=route['frame'],valid=True,hand=False,hand_bounds=None,
                 calibration_sha256='f'*64,last_intrusion_ns=0,last_hand_ns=0,last_unlocated_ns=0,
                 cap_points=cap.tolist(),raised_cap_points=raised.get(n,[]))
        pub.publish(String(data=json.dumps(msg)))
    node.create_timer(.065,frame)
