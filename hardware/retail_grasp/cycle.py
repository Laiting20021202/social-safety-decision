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
from running_driver import running_driver


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('run', 'run-existing', 'check-existing', 'rehearse', 'check'))
    parser.add_argument('--payload', choices=('package', 'empty'), default='package')
    opts = parser.parse_args()
    mock = opts.mode == 'rehearse'
    existing = opts.mode in ('run-existing', 'check-existing')
    direct = os.getenv('OPENARM_DIRECT_START') == '1'
    if direct and not existing:
        parser.error('direct start requires the existing native driver')
    if mock and (os.getenv('ROS_DOMAIN_ID'), os.getenv('ROS_LOCALHOST_ONLY')) != ('189', '1'):
        parser.error('rehearse needs the isolated loopback ROS graph')
    domain = Path(__file__).with_name('ros-domain-id').read_text().strip()
    if not mock and not existing and os.getenv('ROS_DOMAIN_ID') != domain:
        parser.error(f'native physical trial uses ROS domain {domain}')
    if opts.mode in ('run', 'run-existing') and os.getenv('OPENARM_SITE_READY') != '1':
        parser.error('physical trial requires a supported site handover')
    with ExitStack() as resources:
        check_driver = resources.enter_context(running_driver()) if existing else None
        rclpy.init(domain_id=check_driver.identity['domain'] if existing else None)
        resources.callback(rclpy.try_shutdown)
        node = Native(mock, check_driver=check_driver, observe=opts.mode in ('check', 'check-existing'))
        node.direct_start = direct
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
        rest_command = node.prepare()
        if existing:
            if os.getenv('OPENARM_ROUTE') == 'active':
                import json
                request = json.loads((Path(__file__).with_name('active-data') / 'request.json').read_text())
                if request.get('existing_driver') != check_driver.identity:
                    raise RuntimeError('起步取像後原生控制器已變更，請重新啟動本輪。')
            node.existing_hold(node.startup_pose)
            report('running_driver_ready', payload=opts.payload, mode=opts.mode, **check_driver.identity)
        if opts.mode == 'check-existing':
            return
        session = Path(__file__).with_name('active-data') / 'hand-session'
        if session.exists() != (os.getenv('OPENARM_REQUIRE_HAND') == '1'):
            raise RuntimeError('Missing hand-stop launch/session binding')
        if session.exists():
            from active.hand_stop import Guard
            node.hand_guard = Guard(session.read_text(), any_hand=os.getenv('OPENARM_ROUTE') == 'legacy')
            if os.getenv('OPENARM_GRASP_TEST') == '1':
                from rclpy.qos import DurabilityPolicy, QoSProfile
                from std_msgs.msg import Bool

                qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
                publisher = node.create_publisher(Bool, '/cod_grasp/hand_stop', qos)

                def hand_status(stopped):
                    publisher.publish(Bool(data=stopped))
                    report('grasp_test_hand_stop', stopped=stopped)

                node.hand_guard.hand_status = hand_status
                hand_status(False)
            node.hand_guard.check()
            report('hand_stop_attached', session=node.hand_guard.run)
        if os.environ.get('OPENARM_ROUTE') == 'active':
            from active.session import begin
            begin(node, rest_command, opts.payload, keep_driver=existing)
            report('finished', mode=opts.mode)
            return
        stages = cycle(rest_command[:7], rest_command[7:14], rest_command[-1])
        node.validate_route(stages)
        from motion import execute
        report('trial_mode', payload=opts.payload, contact_fixture=mock and opts.payload == 'package')
        execute(node, node.startup_pose, stages, opts.payload, initial_command=rest_command, keep_driver=existing)
        report('finished', mode=opts.mode)


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, ValueError, OSError, KeyboardInterrupt) as exc:
        print(f'STOP: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        sys.exit(1)
