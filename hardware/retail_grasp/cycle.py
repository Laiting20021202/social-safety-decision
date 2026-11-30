#!/usr/bin/env python3
"""Run one cod-snack trial against the installed OpenArm V10 dual-arm controllers."""
import argparse
from contextlib import ExitStack
import os
import sys

import rclpy

from native import Native, report
from route import cycle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('run', 'rehearse', 'check'))
    opts = parser.parse_args()
    mock = opts.mode == 'rehearse'
    if mock and (os.getenv('ROS_DOMAIN_ID'), os.getenv('ROS_LOCALHOST_ONLY')) != ('189', '1'):
        parser.error('rehearse needs the isolated loopback ROS graph')
    if not mock and os.getenv('ROS_DOMAIN_ID') != '0':
        parser.error('native physical trial uses ROS domain 0')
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
        rest = node.prepare()
        stages = cycle(rest[:7], rest[7:14], rest[-1])
        node.validate_route(stages)
        from motion import execute
        execute(node, rest, stages)
        report('finished', mode=opts.mode)


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, ValueError, OSError, KeyboardInterrupt) as exc:
        print(f'STOP: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        sys.exit(1)
