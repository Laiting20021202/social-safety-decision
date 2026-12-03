"""Offline timing, pinch-height and paired free-pouch audit. Raw field images stay local."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from kinematics import Model
from pouch_pose import adjust_stages, lift_slip, seat_shift
from route import JOINTS, LEFT_FINGER, SHELF, joint_limits
from taught import adaptive_stage_rate, free_wrist_turns, load_route, stages_from_recording
from trajectory_profile import Profile, guarded_arm_rate, taught_arm_rate


def timing(stages, rest, adaptive, free_turns):
    q = rest
    result = {}
    for stage in stages:
        # Compare the same path. The real grip contact, stage dwell, communication
        # and refill times are separate from the arm-spline duration.
        if stage.name != 'grasp':
            loaded = stage.name in ('lift', 'carry_to_shelf', 'seat_on_shelf')
            rate = adaptive_stage_rate(stage.name,stage.packet,loaded,free_turns) if adaptive else taught_arm_rate(stage.name)
            path = Profile(q,stage.targets,arm_rate=rate,blend=adaptive and rate>4.5)
            result[stage.name] = result.get(stage.name,0.)+path.duration
        q=stage.targets[-1]
    return result


def run(urdf):
    data=load_route()
    model=Model(urdf)
    home = model.frames(dict.fromkeys((*JOINTS, LEFT_FINGER), 0.))
    base_from_world = np.linalg.inv(home[data['frame']])
    def tip(q):
        return base_from_world @ model.frames(dict(zip((*JOINTS,LEFT_FINGER),[*q,0.] )))[SHELF['tip_link']]
    rest=[0.]*15
    stages=stages_from_recording(data,rest)
    turns = free_wrist_turns(stages, data['fixture'], tip)
    timings=[timing(stages,rest,active,turns) for active in (False,True)]
    trials=[]
    for i,packet in enumerate(data['packets'],1):
        section=[s for s in stages if s.packet==i]
        for delta in [-.008,0.,.008]:
            heights=np.array([-.0002,0.,.0002]) + .084+data['grasp_offset_packet_m'][2]+delta
            shift=seat_shift(packet,data['grasp_offset_packet_m'],heights)
            try:
                corrected=adjust_stages(section,shift,tip,joint_limits(urdf))
            except ValueError as exc:
                trials.append(dict(packet=i,offset_m=delta,held=str(exc)))
                continue
            q=next(s for s in corrected if s.name=='seat_on_shelf').targets[-1]
            ref=np.asarray(packet['precision']['seat'])
            T=tip(q)
            trials.append(dict(packet=i,offset_m=delta,shift_m=shift.tolist(),
                               tcp_error_m=float(np.linalg.norm(T[:3,3]-ref[:3,3]-shift)),
                               rotation_error_deg=float(np.rad2deg(Rotation.from_matrix(T[:3,:3]@ref[:3,:3].T).magnitude()))))
    return dict(spline_seconds={key:{'by_phase':val,'total':sum(val.values())} for key,val in zip(('recorded','adaptive'),timings)},
                empty_wrist_turn_packets=sorted(turns), height_replay=trials)


def hand_replay(urdf):
    from carry_clearance import TransferClearance
    from scene_guard import SceneGuard, detour
    from types import SimpleNamespace
    route=load_route()
    stages=stages_from_recording(route,[0.]*15)
    knots=next(s.targets for s in stages if s.name=='carry_to_shelf' and s.packet==1)
    start=(*knots[3][:-1],.008)
    goals=[(*k[:-1],.008) for k in knots[4:13]]
    geometry=TransferClearance(urdf,route)
    def tip(q):
        return geometry.base_from_world @ geometry.model.frames(dict(zip((*JOINTS,LEFT_FINGER),[*q,0.])))[SHELF['tip_link']]
    # Frozen geometric regression fixture beside the demonstrated transfer.
    # These are synthetic hand coordinates, independently of the field video.
    bounds=np.array([[.20633,-.23866,.17223],[.22633,-.21866,.20623]])
    g=SceneGuard()
    def read(tick,hand):
        last=1_000_000_000
        g.receive(SimpleNamespace(data=json.dumps(dict(stamp_ns=tick,valid=True,hand=hand,frame_id=route['frame'],
                  calibration_sha256='c'*64,last_intrusion_ns=last,last_hand_ns=last,last_unlocated_ns=0,
                  hand_bounds=bounds.tolist(),cap_points=[]))),tick)
    read(10**9,True)
    held=not g.clear(10**9)
    for tick in (1_200_000_000,1_500_000_000,1_900_000_000):
        read(tick,False)
    def make(a,b):
        return Profile(a,b,arm_rate=guarded_arm_rate('carry_to_shelf',True),blend=True)
    def passes(path):
        return geometry.verified(path,1,g.bounds,lambda:None)
    blocked=not passes(make(start,goals))
    revised=detour(start,goals,tip,joint_limits(urdf),passes,make) if held and g.clear(tick) else None
    if not (held and blocked and revised):
        raise ValueError('expected a stationary hold, a blocked direct path and one checked alternative')
    # Put the hand at the rejoin TCP. Every path then has the same occupied endpoint.
    tcp=tip(goals[-1])[:3,3]
    unreachable=np.array([tcp-.015,tcp+.015])
    denied=detour(start,goals,tip,joint_limits(urdf),
                  lambda p:geometry.verified(p,1,unreachable,lambda:None),make) is None
    if not denied:
        raise ValueError('detour accepted an occupied rejoin')
    return dict(held=held,direct_blocked=blocked,detour_waypoints=len(revised),blocked_rejoin_held=denied,
                stale_pair_held=not g.clear(tick+510_000_000),bounds_m=bounds.tolist(),frame=route['frame'])


def score(path):
    data=json.loads(path.read_text())
    bags=data.get('bag_results',[])
    out=dict(seed=data['seed'],full=data['passed'],lifted=sum(b['checks']['lift'] for b in bags),
             motion_policy=data.get('motion_policy','recorded'),
             inputs={k:data['inputs'][k] for k in ('policy_sha256','release_calibration_sha256','urdf_sha256','rollout_sha256')},
             verified_open=sum(x['event']=='opening_verified' for x in data.get('grip_events',[])),
             qualified_bags=sum(b['passed'] for b in bags), failure=data['failure_reason'],
             failed_checks={str(b['bag']):[k for k,v in b['checks'].items() if not v] for b in bags},
             row_spread_m=data.get('row_y_spread_m'),
             arm_contacts=data.get('arm_fixture_or_self_contacts',[]),
             contact_phases=[dict(bag=s['bag'],phase=s['phase']) for s in data['phases']
                             if set(s.get('contacts',{})).intersection(data.get('arm_fixture_or_self_contacts',[]))],
             unintended_contacts=len(data.get('arm_fixture_or_self_contacts',[]))+len(data.get('unexpected_packet_contacts',[])))
    angles=[]
    lift_angles=[]
    seal_motion = []
    for bag in (1,2,3):
        phase={x['phase']:x for x in data['phases'] if x['bag']==bag}
        if all(k in phase and 'tool_from_film' in phase[k] for k in ('close','lift')):
            a,b=[np.asarray(phase[k]['tool_from_film']) for k in ('close','lift')]
            lift_angles.append(float(np.rad2deg(Rotation.from_matrix(a.T@b).magnitude())))
            def seal_at(row):
                # Virtual marker on the printed upper film; this replay uses
                # simulator poses, independent of RGB segmentation performance.
                tool = np.asarray(row['tcp_rotation'])
                center = tool.T @ (np.asarray(row['packet_m']) - row['tip_m'])
                return center + np.asarray(row['tool_from_film']) @ [0.,0.,.072]
            try:
                deg, slip, scale = lift_slip(seal_at(phase['close']),seal_at(phase['lift']))
                seal_motion.append(dict(bag=bag,angle_deg=deg,radial_m=slip,carry_scale=scale))
            except ValueError as error:
                seal_motion.append(dict(bag=bag,held=str(error)))
        if all(k in phase and 'tool_from_film'  in phase[k] for k in ('lift','align')):
            a,b=[np.asarray(phase[k]['tool_from_film']) for k in ('lift','align')]
            angles.append(float(np.rad2deg(Rotation.from_matrix(a.T@b).magnitude())))
    out['close_to_lift_relative_film_deg']=lift_angles
    out['lift_to_align_relative_film_deg']=angles
    out['virtual_seal_lift_replay']=seal_motion
    return out


def paired_cohort(parent, seeds, directories):
    rows = {name:[score(parent / directory / f'seed-{s}.json') for s in seeds]
            for name, directory in directories.items()}
    # Compare bag one on identical scenes. Later bags may be absent when an
    # earlier release failed, so pooling all available bags would bias rotation.
    metric = 'close_to_lift_relative_film_deg'
    matched = [i for i in range(len(seeds)) if all(v[i][metric] for v in rows.values())]
    summary = {}
    for name, reports in rows.items():
        summary[name] = dict(full=sum(r['full'] for r in reports), scenes=len(seeds),
                             qualified_bags=sum(r['qualified_bags'] for r in reports),
                             planned_bags=3*len(seeds),
                             median_first_lift_deg=(float(np.median([reports[i][metric][0] for i in matched]))
                                                    if matched else None))
    return dict(summary=summary, matched_lift_seeds=[seeds[i] for i in matched], scenes=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--urdf',required=True,type=Path)
    parser.add_argument('--study',type=Path,help='Parent of the recorded and candidate Isaac experiment directories')
    parser.add_argument('--verify-detour',action='store_true')
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    report=run(args.urdf.read_text())
    if args.verify_detour:
        report['hand_replay']=hand_replay(args.urdf.read_text())
    if args.study:
        study=json.loads(Path(__file__).with_name('field-study.json').read_text())
        cohorts = [('prealignment','paired_seeds',{'recorded':'paired-recorded','measured':'paired-measured'}),
                   ('centered','centered_validation_seeds',{'recorded':'comparison-validation','centered':'centered-validation'}),
                   ('seam','seam_validation_seeds',{'recorded':'seam-comparison','seam':'seam-validation'}),
                   ('empty_return','return_validation_seeds',{'seam':'return-comparison','clear_return':'guarded-return'})]
        report['isaac'] = {k:paired_cohort(args.study, study[seed_key], dirs) for k,seed_key,dirs in cohorts}
        report['diagnosed_return_replay'] = paired_cohort(
            args.study, study['seam_validation_seeds'],
            {'original':'seam-validation','revised':'return-regression'})
        calibration = json.loads((args.study/'refit-inputs/release-calibration.json').read_text())
        report['release_calibration'] = calibration
        if calibration['selected'] == 'ridge':
            report['isaac']['release_refit'] = paired_cohort(
                args.study, study['seam_validation_seeds'],
                {'original':'seam-validation','refit':'seam-refit'})
        report['study'] = study
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
