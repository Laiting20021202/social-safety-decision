"""Capture on the camera/CAN host. Only preview JPEGs, operator input and saved files cross Wi-Fi."""
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import signal
import struct
import subprocess
import sys
import tarfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SSH = ['ssh', '-T', '-x', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5',
       '-o', 'ServerAliveInterval=3', '-o', 'ServerAliveCountMax=3']
BASE = '.local/state/openarm-teach'
SOURCE = [f'hardware/hand_guided/{name}.py' for name in
          ('record', 'dataset', 'observe', 'motor_watch', 'site_capture')] + [
          'hardware/guarded_curl/frames.py', 'hardware/retail_grasp/kinematics.py', 'docker/fastdds.xml']
MAX_JPEG = 2_000_000


def remote(host, args):
    return [*SSH, host, shlex.join([str(arg) for arg in args])]


def stage(host, files=SOURCE):
    digest = hashlib.sha256()
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode='w:gz') as tar:
        for name in files:
            data = (ROOT / name).read_bytes()
            digest.update(name.encode() + b'\0' + hashlib.sha256(data).digest())
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    dest = f'{BASE}/code/{digest.hexdigest()}'
    install = '''set -eu; umask 077; mkdir -p "$1"
exec 9>"$1.lock"; flock 9
if [ -f "$1/.installed" ]; then cat >/dev/null; else tar -xzf - -C "$1"; touch "$1/.installed"; fi'''
    subprocess.run(remote(host, ['bash', '-ec', install, 'stage', dest]), input=archive.getvalue(), check=True)
    return dest


def stream(folder):
    """Send the latest complete JPEG. A slow viewer can only skip preview frames."""
    last = None
    while not (folder / '.capture-finished').exists():
        path = folder / '.preview.jpg'
        try:
            with path.open('rb') as f:
                modified = os.fstat(f.fileno()).st_mtime_ns
                if modified != last:
                    data = f.read(MAX_JPEG + 1)
                    if not 0 < len(data) <= MAX_JPEG:
                        raise ValueError('Invalid preview JPEG size')
                    sys.stdout.buffer.write(struct.pack('>I', len(data)) + data)
                    sys.stdout.buffer.flush()
                    last = modified
        except FileNotFoundError:
            pass
        time.sleep(.1)


def display(host, script, session):
    import cv2
    import numpy as np
    cmd = remote(host, ['python3', '-u', script, 'stream', session])
    child = subprocess.Popen(cmd, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
    try:
        while True:
            size = child.stdout.read(4)
            if len(size) != 4:
                break
            length, = struct.unpack('>I', size)
            if not 0 < length <= MAX_JPEG:
                raise ValueError('Invalid preview JPEG length')
            data = child.stdout.read(length)
            if len(data) != length:
                break
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is not None:
                cv2.imshow('OpenArm - chest and fixed left', image)
                cv2.waitKey(1)
    finally:
        child.terminate()
        child.wait()
        cv2.destroyAllWindows()


def worker(folder):
    from types import SimpleNamespace
    from record import capture
    import cv2
    args = SimpleNamespace(**json.loads((folder / '.request.json').read_text()))
    # One small preview JPEG at a time. Measurements are archived at acquisition rate.
    def publish(image):
        tmp = folder / '.next-preview.jpg'
        if not cv2.imwrite(str(tmp), image, [cv2.IMWRITE_JPEG_QUALITY, 78]):
            raise OSError('Cannot write the camera preview')
        os.replace(tmp, folder / '.preview.jpg')
    try:
        capture(args, folder, 'local', publish)
    finally:
        (folder / '.capture-finished').touch()


def copy_session(host, session, folder, mode):
    # Publish the session manifest last. Once it says "complete", all RGB-D files are in place.
    base = ['rsync', '-rt', '--partial', '--exclude=/.*', '-e', shlex.join(SSH)]
    dest = [f'{host}:{session}/', str(folder) + '/']
    if mode == 'record':
        # An interrupted SSH foreground process can exit before the NUC finishes flushing.
        settled = """set -eu
for i in {1..40}; do
    test ! -e "$1/.capture-finished" || exit 0
    running=$(docker inspect -f '{{.State.Running}}' "openarm-teach-capture-${1##*/}" 2>/dev/null || true)
    test "$running" = true || exit 0
    sleep .25
done
echo "The NUC is still recording this session" >&2
exit 1"""
        subprocess.run(remote(host, ['bash', '-ec', settled, 'await-capture', session]), check=True)
        subprocess.run([*base, '--exclude=/session.json', *dest], check=True)
        subprocess.run([*base, '--include=/session.json', '--exclude=*', *dest], check=True)
    else:
        subprocess.run([*base, *dest], check=True)


def finish_copy(host, session, folder, mode):
    log = folder / '.copy.log'
    print(f'正在把回合複製到 {folder}。複製期間可按 Ctrl+C 回到終端，傳輸會在背景繼續。', flush=True)
    with log.open('a') as output:
        child = subprocess.Popen([sys.executable, __file__, 'copy', host, session, str(folder), mode],
                                 stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                 start_new_session=True)
    try:
        code = child.wait()
    except KeyboardInterrupt:
        print(f'工作站仍在背景複製。傳輸紀錄 {log}', flush=True)
        return False
    if code:
        raise RuntimeError(f'工作站複製未完成，原始資料位於 {host}:~/{session}，傳輸紀錄 {log}')
    return True


def acquire(args, folder):
    host = args.can_host
    code = stage(host)
    session = f'{BASE}/sessions/{folder.name}'
    script = code + '/hardware/hand_guided/site_capture.py'
    settings = {k: v for k, v in vars(args).items() if k != 'output'}
    settings['local_folder'] = str(folder)
    create = 'set -eu; umask 077; mkdir -p "$1"; mkdir "$2"; cat > "$2/.request.json"'
    subprocess.run(remote(host, ['bash', '-ec', create, 'session', f'{BASE}/sessions', session]),
                   input=json.dumps(settings).encode(), check=True)
    print(f'NUC 原始資料 {host}:~/{session}', flush=True)
    launch = '''set -eu
test "$(docker inspect -f '{{.State.Running}}' openarm-dev)" = true
image=$(docker inspect -f '{{.Image}}' openarm-dev)
exec docker run --rm -i --init --label org.openarm.teach.capture=rgbd --name "openarm-teach-capture-${2##*/}" \
  --network host --user "$(id -u):$(id -g)" \
  --cap-drop ALL --security-opt no-new-privileges -e HOME=/tmp -e ROS_HOME=/tmp/ros \
  -e ROS_DOMAIN_ID=88 -e ROS_LOCALHOST_ONLY=0 -e RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
  -e FASTRTPS_DEFAULT_PROFILES_FILE=/project/docker/fastdds.xml -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$PWD/$1:/project:ro" -v "$PWD/$2:/capture:rw" --entrypoint bash "$image" -ec \
  'source /opt/ros/humble/setup.bash;
   exec /usr/bin/python3 -u /project/hardware/hand_guided/site_capture.py worker /capture' '''
    preview = None
    try:
        if args.preview:
            preview = subprocess.Popen([sys.executable, __file__, 'display', host, script, session],
                                       stdin=subprocess.DEVNULL, start_new_session=True)
        returncode = subprocess.run(remote(host, ['bash', '-ec', launch, 'capture', code, session])).returncode
    finally:
        if preview:
            try:
                os.killpg(preview.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            preview.wait()
        local_ready = finish_copy(host, session, folder, args.mode)
    if returncode:
        raise RuntimeError(f'NUC 採集已停止（exit {returncode}），資料保留在 {folder}')
    if local_ready:
        print(f'工作站資料 {folder}', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'worker':
        try:
            worker(Path(sys.argv[2]))
        except (RuntimeError, ValueError, OSError, KeyboardInterrupt) as exc:
            sys.exit(f'NUC 採集停止 {exc or "interrupted"}')
    elif sys.argv[1] == 'copy':
        copy_session(sys.argv[2], sys.argv[3], Path(sys.argv[4]), sys.argv[5])
    elif sys.argv[1] == 'stream':
        try:
            stream(Path(sys.argv[2]))
        except BrokenPipeError:
            pass
    elif sys.argv[1] == 'display':
        display(*sys.argv[2:])
