#!/usr/bin/env python3
"""Capture the resident lab software without pausing it or copying user credentials."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile

PRIVATE_NAMES = {'.ssh', '.aws', '.docker', '.kube', '.azure', '.codex', '.copilot', '.gnupg', '.git',
                 '.vscode-server', '.cache', '.bash_history', '.lesshst',
                 '.python_history', '.git-credentials', '.gitconfig', '.netrc',
                 '.npmrc', '.pypirc', '.env', 'auth.json', 'credentials'}
ROOT_EXCLUDES = ('dev', 'proc', 'sys', 'run', 'tmp', 'var/log', 'var/cache',
                 'root/.ros', 'root/.config', 'root/openarm', 'root/openarm_bags',
                 'root/openarm_v19_left_grasp_trace', 'etc/apt/auth.conf.d',
                 'etc/shadow', 'etc/shadow-', 'etc/gshadow', 'etc/gshadow-',
                 'etc/apt/auth.conf', 'etc/ssl/private', 'etc/wireguard')
RUNTIME_ENV = {'PATH', 'LANG', 'LC_ALL', 'ROS_DISTRO', 'DEBIAN_FRONTEND', 'TZ',
               'LIBREALSENSE_VERSION', 'QT_X11_NO_MITSHM', 'DISPLAY'}
# Ubuntu package checksum verification confirms these are shipped self-test fixtures.
PUBLIC_FIXTURES = {
    'usr/lib/x86_64-linux-gnu/libgnutls.so.30.31.0':
        '55ef3c5cf96f363ee3587a702108949e443caab2c40fb903f676c9667e8a789c',
    'usr/lib/python3/dist-packages/tornado/test/test.key':
        '2e0cf9ea003b8125d46d34df8870061726525de3c10cfac96653d13eef00a5e6',
}
WORKSPACE_DIRS = {'docker', 'ros2_ws', 'config', 'launch', 'scripts', 'perception',
                  'master_openarm', 'openarm_urdf', 'build', 'install'}
WORKSPACE_SUFFIXES = {'.py', '.sh', '.md', '.yaml', '.yml', '.json', '.xacro', '.xml'}
SECRETS = re.compile(rb'-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----\r?\n[A-Za-z0-9+/=]{32,}|'
                     rb'(?:gh[pousr]_[A-Za-z0-9]{30,}|'
                     rb'github_pat_[A-Za-z0-9_]{50,}|AKIA[0-9A-Z]{16}|'
                     rb'sk-(?:proj-[A-Za-z0-9_-]{40,}|[A-Za-z0-9]{48}))'
                     rb'(?![A-Za-z0-9_])')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def excluded(name, rootfs=False):
    path = PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('Unsafe archive path: ' + name)
    if PRIVATE_NAMES.intersection(path.parts) or any(p.startswith('.env.') for p in path.parts):
        return True
    name = str(path)
    return rootfs and (any(name == p or name.startswith(p + '/') for p in ROOT_EXCLUDES)
                       or name.startswith('etc/ssh/ssh_host_'))


class CheckedReader:
    def __init__(self, stream, name):
        self.stream, self.name = stream, name
        self.hash = hashlib.sha256()
        self.tail = b''

    def read(self, size=-1):
        data = self.stream.read(size)
        buffer = self.tail + data
        for match in SECRETS.finditer(buffer):
            preceding = buffer[match.start()-1:match.start()] if match.start() else b''
            if ((not preceding or not (preceding.isalnum() or preceding == b'_'))
                    and self.name.lstrip('/') not in PUBLIC_FIXTURES):
                raise ValueError('Credential pattern requires review: ' + self.name)
        self.tail = data[-256:]
        self.hash.update(data)
        return data

    def finish(self):
        value = self.hash.hexdigest()
        approved = PUBLIC_FIXTURES.get(self.name.lstrip('/'))
        if approved is not None and approved != value:
            raise ValueError('Public test fixture differs from reviewed package: ' + self.name)
        return value


def copy_archive(source, destination, rootfs=True):
    files, omissions = {}, []
    with tarfile.open(fileobj=source, mode='r|') as src, \
            tarfile.open(destination, mode='w:gz', compresslevel=1) as dst:
        for member in src:
            if excluded(member.name, rootfs=rootfs):
                if member.isdir():
                    omissions.append(member.name)
                continue
            if member.isfile():
                reader = CheckedReader(src.extractfile(member), member.name)
                dst.addfile(member, reader)
                files[member.name] = reader.finish()
            elif member.islnk():
                if excluded(member.linkname, rootfs=rootfs):
                    raise ValueError('Hard link targets an omitted file: ' + member.name)
                dst.addfile(member)
                if member.linkname not in files:
                    raise ValueError('Hard link target must precede it: ' + member.name)
                files[member.name] = files[member.linkname]
            elif member.isdir() or member.issym():
                dst.addfile(member)
    return files, omissions


def workspace_archive(root, destination):
    files = {}
    with tarfile.open(destination, 'w:gz', compresslevel=1, dereference=False) as dst:
        def visit(path):
            rel = path.relative_to(root)
            if excluded(str(rel)) or 'log' in rel.parts or '__pycache__' in rel.parts:
                return
            member = dst.gettarinfo(str(path), arcname=str(rel))
            if member.isfile():
                with path.open('rb') as stream:
                    reader = CheckedReader(stream, str(rel))
                    dst.addfile(member, reader)
                    files[str(rel)] = reader.finish()
            elif member.isdir():
                dst.addfile(member)
                for child in sorted(path.iterdir()):
                    visit(child)
            elif member.issym() or member.islnk():
                dst.addfile(member)
                if member.islnk():
                    files[str(rel)] = digest(path)
        for path in sorted(root.iterdir()):
            if path.name in WORKSPACE_DIRS or (path.is_file() and path.suffix in WORKSPACE_SUFFIXES):
                visit(path)
    changed = [name for name, value in files.items() if digest(root / name) != value]
    if changed:
        raise ValueError('Workspace changed during capture: ' + ', '.join(changed[:5]))
    return files


def command(*args):
    return subprocess.check_output(args)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--container', default='openarm-dev')
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    c, = json.loads(command('docker', 'inspect', args.container))
    workspace = Path(next(m['Source'] for m in c['Mounts'] if m['Destination'] == '/root/openarm'))
    before = command('docker', 'exec', args.container, 'cat', '/var/lib/dpkg/status')
    process = subprocess.Popen(['docker', 'export', args.container], stdout=subprocess.PIPE)
    try:
        files, omissions = copy_archive(process.stdout, args.output / 'rootfs.tar.gz')
        if process.wait():
            raise RuntimeError('docker export failed')
    finally:
        process.stdout.close()
        if process.poll() is None:
            process.terminate()
            process.wait()
    work_files = workspace_archive(workspace, args.output / 'workspace.tar.gz')
    after = command('docker', 'exec', args.container, 'cat', '/var/lib/dpkg/status')
    if before != after or files.get('var/lib/dpkg/status') != hashlib.sha256(before).hexdigest():
        raise ValueError('Package database changed during capture')
    (args.output / 'dpkg-status.txt').write_bytes(before)
    (args.output / 'pip-freeze.txt').write_bytes(command('docker', 'exec', args.container,
                                                       'python3', '-m', 'pip', 'freeze', '--all'))
    config = {k: c['Config'].get(k) for k in ('Entrypoint', 'Cmd', 'User', 'WorkingDir', 'Shell')}
    environment = c['Config'].get('Env', [])
    unknown = [value.split('=', 1)[0] for value in environment
               if value.split('=', 1)[0] not in RUNTIME_ENV]
    if unknown:
        raise ValueError('Unreviewed environment names: ' + ', '.join(unknown))
    config['Env'] = environment
    record = {'source_container': c['Id'], 'source_image': c['Image'],
              'source_workspace': str(workspace), 'source_config': config,
              'rootfs_files': files, 'workspace_files': work_files,
              'rootfs_exclusions': list(ROOT_EXCLUDES), 'private_names_excluded': sorted(PRIVATE_NAMES),
              'approved_public_fixtures': PUBLIC_FIXTURES,
              'workspace_roots_included': sorted(WORKSPACE_DIRS),
              'omitted_directories': omissions,
              'consistency': 'No pause; package database and captured workspace hashes verified stable. '
                             'Runtime memory, logs, credentials, datasets and Git history are excluded.',
              'artifacts': {name: {'sha256': digest(args.output / name),
                                   'bytes': (args.output / name).stat().st_size}
                            for name in ('rootfs.tar.gz', 'workspace.tar.gz')}}
    (args.output / 'capture.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({'artifacts': record['artifacts'], 'rootfs_files': len(files),
                      'workspace_files': len(work_files), 'output': str(args.output)}, indent=2))


if __name__ == '__main__':
    main()
