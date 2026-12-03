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
    parser.add_argument('--route', choices=('taught', 'legacy'), default=os.getenv('OPENARM_ROUTE', 'taught'))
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
        rest_command = node.prepare()
        taught = load_route() if opts.route == 'taught' else None
        stages = (stages_from_recording(taught, rest_command) if taught else
                  cycle(rest_command[:7], rest_command[7:14], rest_command[-1]))
        node.validate_route(stages, taught)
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
