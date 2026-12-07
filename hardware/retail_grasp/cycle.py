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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('run', 'rehearse', 'check'))
    parser.add_argument('--payload', choices=('package', 'empty'), default='package')
    opts = parser.parse_args()
    mock = opts.mode == 'rehearse'
    if mock and (os.getenv('ROS_DOMAIN_ID'), os.getenv('ROS_LOCALHOST_ONLY')) != ('189', '1'):
        parser.error('rehearse needs the isolated loopback ROS graph')
    domain = Path(__file__).with_name('ros-domain-id').read_text().strip()
    if not mock and os.getenv('ROS_DOMAIN_ID') != domain:
        parser.error(f'native physical trial uses ROS domain {domain}')
    if opts.mode == 'run' and os.getenv('OPENARM_SITE_READY') != '1':
        parser.error('physical trial requires a supported site handover')
    with ExitStack() as resources:
        rclpy.init()
        resources.callback(rclpy.try_shutdown)
        node = Native(mock)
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
        if trace:
            stream = resources.enter_context(Path(trace).open('x'))
            node.record_tracking(stream)
        session = Path(__file__).with_name('active-data') / 'hand-session'
        if session.exists() != (os.getenv('OPENARM_REQUIRE_HAND') == '1'):
            raise RuntimeError('Missing hand-stop launch/session binding')
        if session.exists():
            from active.hand_stop import Guard
            node.hand_guard = Guard(session.read_text(), any_hand=os.getenv('OPENARM_ROUTE') == 'legacy')
            node.hand_guard.check()
            report('hand_stop_attached', session=node.hand_guard.run)
        if os.environ.get('OPENARM_ROUTE') == 'active':
            if opts.mode not in ('run', 'rehearse'):
                raise ValueError('active requires a fresh supported startup')
            from active.session import begin
            begin(node, node.prepare(), opts.payload)
            report('finished', mode=opts.mode)
            return
        rest_command = node.prepare()
        stages = cycle(rest_command[:7], rest_command[7:14], rest_command[-1])
        node.validate_route(stages)
        from motion import execute
        report('trial_mode', payload=opts.payload, contact_fixture=mock and opts.payload == 'package')
        execute(node, node.startup_pose, stages, opts.payload, initial_command=rest_command)
        report('finished', mode=opts.mode)


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, ValueError, OSError, KeyboardInterrupt) as exc:
        print(f'STOP: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        sys.exit(1)
