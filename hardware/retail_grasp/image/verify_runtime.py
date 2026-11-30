"""Check the selected container's source, active configuration and loadable plugin."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path

from ament_index_python.packages import get_package_prefix, get_package_share_directory


def verify():
    root = Path('/root/openarm')
    lock = json.loads(Path(__file__).with_name('native-lock.json').read_text())
    installed = 0
    for rel, expected in lock['files'].items():
        source = root / rel
        paths = [source]
        for package in ('openarm_description', 'openarm_bringup'):
            parts = Path(rel).parts
            if package in parts:
                suffix = parts[parts.index(package)+1:]
                if suffix[0] in ('config', 'urdf', 'launch', 'meshes'):
                    paths.append(Path(get_package_share_directory(package)).joinpath(*suffix))
                    installed += 1
        for path in paths:
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise RuntimeError('native configuration differs from the reviewed installation: ' + str(path))
    library = Path(get_package_prefix('openarm_hardware'))/'lib/libopenarm_hardware.so'
    ctypes.CDLL(str(library))
    print(f'Native source verified ({len(lock["files"])} files); {installed} installed assets and {library} verified.')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check-fifo', action='store_true')
    args = ap.parse_args()
    verify()
    if args.check_fifo:
        # Short-lived process tests the exact RT policy seen in the lab controller log.
        try:
            os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(50))
        finally:
            os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))
        print('FIFO priority 50 available to the controller process')
