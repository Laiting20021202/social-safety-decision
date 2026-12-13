#!/usr/bin/env python3
"""Download the pinned lab archives, verify every SHA-256, and build offline."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import urllib.request

HERE = Path(__file__).resolve().parent


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def download(asset, cache):
    name = asset['name']
    if Path(name).name != name or not re.fullmatch(r'[0-9a-f]{64}', asset['sha256']):
        raise ValueError('Invalid artifact manifest')
    target = cache / name
    if target.exists() and digest(target) == asset['sha256']:
        return target
    if not asset['url'].startswith('https://github.com/Laiting20021202/social-safety-decision/releases/download/'):
        raise ValueError('Unexpected artifact origin')
    temporary = target.with_name(target.name + '.partial')
    print('Downloading ' + name, flush=True)
    with urllib.request.urlopen(asset['url'], timeout=60) as response, temporary.open('wb') as output:
        shutil.copyfileobj(response, output, 1024 * 1024)
    if temporary.stat().st_size != asset['bytes'] or digest(temporary) != asset['sha256']:
        raise ValueError('Artifact checksum/size mismatch: ' + name)
    temporary.replace(target)
    return target


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache', type=Path, required=True, help='dedicated archive/build directory')
    ap.add_argument('--tag', help='new tag; an existing different image is never replaced')
    ap.add_argument('--container', help='optional new resident container, without network or hardware')
    ap.add_argument('--download-only', action='store_true')
    args = ap.parse_args()
    lock = json.loads((HERE / 'snapshot.lock.json').read_text())
    tag = args.tag or lock['tag']
    args.cache.mkdir(parents=True, exist_ok=True)
    for asset in lock['assets']:
        download(asset, args.cache)
    for name, record in lock['archives'].items():
        if Path(name).name != name or any(Path(part).name != part for part in record['parts']):
            raise ValueError('Invalid archive path')
        target = args.cache / name
        if not target.exists() or digest(target) != record['sha256']:
            temporary = target.with_name(target.name + '.assembling')
            with temporary.open('wb') as output:
                for part in record['parts']:
                    with (args.cache / part).open('rb') as source:
                        shutil.copyfileobj(source, output, 1024 * 1024)
            if digest(temporary) != record['sha256']:
                raise ValueError('Reassembled archive checksum mismatch: ' + name)
            temporary.replace(target)
    if args.download_only:
        return
    exists = subprocess.run(['docker', 'image', 'inspect', tag], capture_output=True, text=True)
    if exists.returncode == 0:
        image, = json.loads(exists.stdout)
        if image['Config'].get('Labels', {}).get('org.openarm.lab.snapshot') != lock['snapshot_id']:
            raise ValueError('Refusing to replace existing image: ' + tag)
    elif exists.returncode != 1 or 'No such image' not in exists.stderr:
        raise RuntimeError(exists.stderr.strip())
    else:
        shutil.copy2(HERE / 'Dockerfile.snapshot', args.cache / 'Dockerfile.snapshot')
        (args.cache / '.dockerignore').write_text('*\n!rootfs.tar.gz\n!workspace.tar.gz\n!Dockerfile.snapshot\n')
        subprocess.run(['docker', 'build', '--network=none', '-f', str(args.cache / 'Dockerfile.snapshot'),
                        '-t', tag, str(args.cache)], check=True)
    if args.container:
        # Deliberately no host network, USB, CAN, restart policy or control entrypoint.
        subprocess.run(['docker', 'run', '-d', '--name', args.container, '--network=none',
                        '--restart=no', '--entrypoint=/bin/sleep', tag, 'infinity'], check=True)
    print('Verified lab environment: ' + tag)


if __name__ == '__main__':
    main()
