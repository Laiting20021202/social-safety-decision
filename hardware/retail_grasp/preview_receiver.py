"""Receive complete Thor clouds or NUC camera previews over authenticated SSH."""
import fcntl
import os
from pathlib import Path
import select
import shlex
import struct
import subprocess
import sys
import time

MAX_FRAME = 4_500_000
SSH = ['ssh','-T','-x','-o','BatchMode=yes','-o','ConnectTimeout=4','-o','ServerAliveInterval=2',
       '-o','ServerAliveCountMax=2']
CLOUD = [*SSH, 'thor', 'docker exec -i openarm-teach-temporal python3 -u /teach/temporal_input.py leased-preview']


def running(version, teaching=False):
    name, label = (('openarm-teach-rviz', 'org.openarm.teach.config') if teaching else
                   ('laiting-openarm-cod-rviz', 'org.openarm.trial.version'))
    probe = subprocess.run(['docker','inspect','-f',
        '{{.State.Running}} {{index .Config.Labels "'+label+'"}}',name],
        capture_output=True, text=True, timeout=5)
    return probe.returncode == 0 and probe.stdout.strip() == 'true '+version


def transfer(folder, version, teaching=False, rgb=None):
    command = CLOUD
    if rgb:
        env = ('source /opt/ros/humble/setup.bash; unset FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE; '
               'export ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp; exec python3 -u "$1" --leased-rgb "$2"')
        command = [*SSH, 'tidybot_openarm', shlex.join(['docker','exec','-i','openarm-dev','bash','-ec',env,'rgb',*rgb])]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
    buffer = bytearray()
    next_check = 0.
    try:
        while process.poll() is None:
            if time.monotonic() >= next_check:
                if not running(version, teaching):
                    return False
                try:
                    process.stdin.write(b'.')
                except BrokenPipeError:
                    break
                next_check = time.monotonic()+1.
            if not select.select([process.stdout], [], [], 1.)[0]:
                continue
            chunk = os.read(process.stdout.fileno(),65536)
            if not chunk:
                break
            buffer.extend(chunk)
            while len(buffer) >= 4:
                size = struct.unpack_from('!I',buffer)[0]
                if not 24 <= size <= MAX_FRAME:
                    return True
                if len(buffer) < size+4:
                    break
                if rgb:
                    if buffer[4] > 1:
                        return True
                    name = ('chest-rgb','left-rgb')[buffer[4]]
                    start = 5
                else:
                    name, start = 'latest', 4
                incoming = folder/(name+'.incoming')
                incoming.write_bytes(buffer[start:4+size])
                os.replace(incoming, folder/name)
                del buffer[:4+size]
    finally:
        process.stdin.close()
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        process.stdout.close()
    return True


def main(folder, version, teaching=False, rgb=None):
    with (folder/('rgb-receiver.lock' if rgb else 'receiver.lock')).open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        while running(version, teaching):
            if not transfer(folder,version,teaching,rgb):
                break
            time.sleep(1.)


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2], sys.argv[3:] == ['--teach'],
         sys.argv[4:] if sys.argv[3:4] == ['--rgb'] and len(sys.argv) == 6 else None)
