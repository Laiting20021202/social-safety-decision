#!/usr/bin/env python3
"""Run one cod-snack trial against the installed OpenArm V10 dual-arm controllers."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import os
import sys

import rclpy

from native import Native, report
from route import cycle
from taught import load_route, stages_from_recording
from running_driver import running_driver


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('run', 'run-existing', 'check-existing', 'rehearse', 'check'))
    parser.add_argument('--payload', choices=('package', 'empty'), default='package')
    parser.add_argument('--route', choices=('taught', 'adaptive', 'visual', 'auto-visual', 'legacy'), default=os.getenv('OPENARM_ROUTE', 'taught'))
    opts = parser.parse_args()
    mock = opts.mode == 'rehearse'
    existing = opts.mode in ('run-existing', 'check-existing')
    if mock and (os.getenv('ROS_DOMAIN_ID'), os.getenv('ROS_LOCALHOST_ONLY')) != ('189', '1'):
        parser.error('rehearse needs the isolated loopback ROS graph')
    domain = Path(__file__).with_name('ros-domain-id').read_text().strip()
    if not mock and os.getenv('ROS_DOMAIN_ID') != domain:
        parser.error(f'native physical trial uses ROS domain {domain}')
    if opts.mode in ('run', 'run-existing') and os.getenv('OPENARM_SITE_READY') != '1':
        parser.error('physical trial requires a supported site handover')
    with ExitStack() as resources:
        rclpy.init()
        resources.callback(rclpy.try_shutdown)
        check_driver = resources.enter_context(running_driver(domain)) if existing else None
        node = Native(mock, check_driver=check_driver, observe=opts.mode in ('check', 'check-existing'))
        resources.callback(node.destroy_node)
        if node.wire:
            resources.callback(node.wire.close)
        if opts.mode == 'check':
            node.pump(.6)
            raw = node.wire.current()
            report('motor_readback', positions={n:v[1] for n,v in raw.items()},
                   status={n:v[2] for n,v in raw.items()})
            return
        trace = os.environ.get('OPENARM_TRACKING_FILE') if mock else Path(__file__).with_name('tracking.jsonl')
        if trace and opts.mode != 'check-existing':
            stream = resources.enter_context(Path(trace).open('x'))
            node.record_tracking(stream)
        if opts.route in ('adaptive','visual','auto-visual'):
            from scene_guard import SceneGuard
            from std_msgs.msg import String
            node.scene_protected = True
            node.scene_guard = SceneGuard()
            auto=opts.route=='auto-visual'
            token=('f'*64 if mock else Path(__file__).with_name('auto-session').read_text().strip()) if auto else None
            if auto and (len(token)!=64 or any(c not in '0123456789abcdef' for c in token)):
                raise RuntimeError('invalid automatic observation session')
            prefix='/cod_grasp/auto_'+token+'/' if auto else None
            node.scene_topic = prefix+'guard' if auto else '/cod_grasp/observations'
            node.create_subscription(String, node.scene_topic, node.scene_guard.receive, 1)
            vision_feedback=None
            if opts.route in ('visual','auto-visual'):
                from shelf_feedback import ShelfFeedback, POUCH_TOPIC
                node.pouch_topic=prefix+'pouches' if auto else POUCH_TOPIC
                vision_feedback=ShelfFeedback(auto_session=token)
                node.create_subscription(String,node.pouch_topic,vision_feedback.receive,1)
            if mock:
                from rehearse_scene import start
                start(node,load_route())
            import time
            end = time.monotonic()+4.
            while time.monotonic()<end:
                node.pump(.04)
                if (node.scene_guard.clear() and (not auto or node.scene_guard.digest==token) and node.count_publishers(node.scene_topic)==1 and
                        (vision_feedback is None or auto or (vision_feedback.ready(node.scene_guard.digest,time.time_ns())
                         and node.count_publishers(POUCH_TOPIC)==1))):
                    break
            else:
                if auto: raise RuntimeError('本輪雙鏡貨架或人手觀測尚未就緒，請查看工作站 fused.log。')
                raise RuntimeError('雙機位觀測或背板尚未就緒。請先執行 observe 並核對登錄外參。')
        rest_command = node.prepare()
        taught = load_route() if opts.route in ('taught','adaptive','visual','auto-visual') else None
        stages = (stages_from_recording(taught, rest_command) if taught else
                  cycle(rest_command[:7], rest_command[7:14], rest_command[-1]))
        node.validate_route(stages, taught)
        if opts.route in ('adaptive','visual','auto-visual'):
            from carry_clearance import TransferClearance
            from taught import free_wrist_turns
            node.measured_route = taught
            node.transfer_clearance = TransferClearance(node.xml, taught)
            node.base_from_world = node.transfer_clearance.base_from_world
            node.free_turns = free_wrist_turns(stages, taught['fixture'], lambda q: node.base_from_world @ node.tip(q))
            if opts.route in ('visual','auto-visual'):
                from shelf_control import VisualShelf
                node.visual=VisualShelf(node,vision_feedback,taught)
        if existing:
            node.existing_hold(node.startup_pose)
            report('running_driver_ready', payload=opts.payload, mode=opts.mode)
        if opts.mode == 'check-existing':
            return
        from motion import execute
        report('trial_mode', payload=opts.payload, route=opts.route, contact_fixture=mock and opts.payload == 'package')
        execute(node, node.startup_pose, stages, opts.payload,
                keep_driver=existing, initial_command=rest_command)
        report('finished', mode=opts.mode)


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, ValueError, OSError, KeyboardInterrupt) as exc:
        print(f'STOP: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        sys.exit(1)
