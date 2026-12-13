#!/usr/bin/env python3
"""Compare the restored software bytes and symlink targets to the captured index."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path

DOCKER_RUNTIME_FILES = {'etc/hosts', 'etc/hostname', 'etc/resolv.conf'}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('index', type=Path)
    args = ap.parse_args()
    with gzip.open(args.index, 'rt') as stream:
        index = json.load(stream)
    failures = []; checked_files = checked_links = 0
    for kind, prefix in [('rootfs', Path('/')), ('workspace', Path('/root/openarm'))]:
        for name, expected in index[kind + '_files'].items():
            if kind == 'rootfs' and name in DOCKER_RUNTIME_FILES:
                continue
            try:
                if digest(prefix / name) != expected:
                    failures.append(kind + ':' + name)
            except OSError:
                failures.append(kind + ':' + name)
            checked_files += 1
        for name, target in index[kind + '_links'].items():
            try:
                if os.readlink(prefix / name) != target:
                    failures.append(kind + ':symlink:' + name)
            except OSError:
                failures.append(kind + ':symlink:' + name)
            checked_links += 1
    result = {'files_checked': checked_files, 'symlinks_checked': checked_links,
              'docker_runtime_files_excluded': sorted(DOCKER_RUNTIME_FILES),
              'mismatches': failures, 'software_files_verified': not failures}
    print(json.dumps(result, indent=2))
    return bool(failures)


if __name__ == '__main__':
    raise SystemExit(main())
