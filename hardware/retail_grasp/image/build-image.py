#!/usr/bin/env python3
"""Build the project image from a reviewed site tree or its pinned public ancestor."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
LOCK = json.loads((HERE/'native-lock.json').read_text())


def digest(path):
    with path.open('rb') as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify(root):
    mismatch = [s for s, h in LOCK['files'].items()
                if not (root / s).is_file() or digest(root / s) != h]
    if mismatch:
        raise ValueError('Native source parity failed: ' + ', '.join(mismatch[:6]))


def stage(root, target):
    for name in LOCK['files']:
        path = target/name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root/name, path)
        shutil.copymode(root/name, path)
    try:
        verify(target)
    except ValueError:
        subprocess.run(['patch','--batch','--forward','--fuzz=0','-p1','-i',str(HERE/'lab-site.patch')],
                       cwd=target, check=True)
        verify(target)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, help='local lab snapshot or checkout at the locked commit')
    ap.add_argument('--base', default=os.environ.get('OPENARM_BASE_IMAGE','ros:humble-ros-base-jammy'))
    ap.add_argument('--tag', default=os.environ.get('OPENARM_TEST_IMAGE','laiting-openarm-test:humble'))
    args = ap.parse_args()
    with tempfile.TemporaryDirectory(prefix='openarm-build-') as tmp:
        root = Path(tmp); context = root/'context'; context.mkdir()
        src = args.source
        if src is None:
            src = root/'upstream'
            subprocess.run(['git','init','-q',str(src)],check=True)
            git = ['git','-C',str(src)]
            subprocess.run([*git,'remote','add','origin',LOCK['repository']],check=True)
            subprocess.run([*git,'fetch','--depth=1','--filter=blob:none','origin',LOCK['commit']],check=True)
            # Git 2.34 may fetch missing blobs one by one during a path checkout.
            # Request the locked tree's blob IDs together before checking it out.
            listing = subprocess.check_output([*git,'ls-tree','-r','FETCH_HEAD','--','environment.sh',*LOCK['roots']],
                                              text=True)
            objects = {line.split('\t',1)[1]:line.split()[2] for line in listing.splitlines()}
            wanted = sorted({objects[name] for name in LOCK['files']})
            subprocess.run([*git,'-c','gc.auto=0','fetch','--no-tags','--no-write-fetch-head','--filter=blob:none',
                            '--stdin','origin'],input='\n'.join(wanted)+'\n',text=True,check=True)
            subprocess.run([*git,'checkout',LOCK['commit'],'--',*LOCK['files']],check=True)
        stage(src,context/'source')
        for filename in ('Dockerfile','native-entrypoint.sh'):
            shutil.copy2(HERE/filename,context/filename)
        subprocess.run(['docker','build','--build-arg','BASE_IMAGE='+args.base,'-t',args.tag,str(context)],check=True)


if __name__ == '__main__':
    main()
