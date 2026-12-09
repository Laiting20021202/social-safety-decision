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
    if os.getenv('OPENARM_ROUTE') in ('visual','auto-visual'):
        start_optical_fixture(node,route)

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


def start_optical_fixture(node,route):
    """Independent deterministic held transform and slot fixture on the isolated mock ROS graph."""
    from route import JOINTS
    from scipy.spatial.transform import Rotation
    from shelf_control import nominal_grasp
    from shelf_feedback import PROTOCOL,POUCH_TOPIC
    pub=node.create_publisher(String,getattr(node,'pouch_topic',POUCH_TOPIC),1)
    placed={}
    fixture=route['fixture']
    def frame():
        views=[]
        stage=node.stage.split('/',1)
        if (len(stage)==2 and stage[0] in ('bag1','bag2','bag3') and node.last is not None and
                hasattr(node,'base_from_world')):
            n=int(stage[0][-1])
            state=node.last[1]
            joints=dict(zip(state.name,state.position))
            if all(k in joints for k in JOINTS):
                q=[joints[k] for k in JOINTS]
                T=node.base_from_world @ node.tip(q)
                transform=nominal_grasp(route['packets'][n-1])
                transform[:3,3]+=np.array([.003,0.,(-.003,0.,.003)[n-1]])
                transform[:3,:3]=transform[:3,:3]@Rotation.from_euler('z',(2.,-2.,1.)[n-1],degrees=True).as_matrix()
                held=T@transform
                extent=np.abs(held[2,:3])@[.007,.059,.084]
                if n not in placed and stage[1]=='release_on_shelf' and q[-1]>.017:
                    # Physical shelf support and post-opening settling are modelled here, never on domain 4.
                    settled=np.eye(4)
                    yaw=(1.5,-1.,8.)[n-1]
                    settled[:3,:3]=Rotation.from_euler('zy',[yaw,12.],degrees=True).as_matrix()
                    settled[:3,3]=[0.,held[1,3],
                                   fixture['deck_z_m']+abs(settled[2,:3])@[.007,.059,.084]]
                    # The released pouch settles onto the deck against the observed back
                    # support. Derive its final x from its own tilted thickness and width.
                    support=np.array([1.,0.,0.]) if n==1 else placed[n-1][:3,0]
                    plane=fixture['board_x_m'] if n==1 else support@placed[n-1][:3,3]-.007
                    projected=abs(support@settled[:3,:3])@[.007,.059,.084]
                    settled[0,3]=(plane-projected-support[1:]@settled[1:3,3])/support[0]
                    placed[n]=settled
                if n not in placed and stage[1] in ('lift','carry_to_shelf','seat_on_shelf','release_on_shelf'):
                    views.append((held,float(held[2,3]-extent)))
        views.extend((T,fixture['deck_z_m']) for T in placed.values())
        vals=[dict(pose=T.tolist(),size_m=[.118,.168],edge_z_m=z,inliers=32,rms_mm=1.) for T,z in views]
        msg=dict(protocol=PROTOCOL,frame_id=route['frame'],stamp_ns=time.time_ns(),
                 chest_sha256='f'*64,calibration_sha256='d'*64,registration_error_m=.001,views=dict(chest=vals,left=vals))
        if os.getenv('OPENARM_ROUTE')=='auto-visual':
            msg.update(base_from_shelf=np.eye(4).tolist(),frame_id='retail_observed_shelf',calibration_sha256='f'*64)
        pub.publish(String(data=json.dumps(msg)))
    node.create_timer(.085,frame)
