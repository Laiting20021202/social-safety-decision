"""Receive the latest complete Thor preview over the workstation's authenticated SSH link."""
import fcntl
import os
from pathlib import Path
import select
import struct
import subprocess
import sys
import time

MAX_FRAME = 4_500_000
SSH = ['ssh','-T','-x','-o','BatchMode=yes','-o','ConnectTimeout=4','-o','ServerAliveInterval=2',
       '-o','ServerAliveCountMax=2','thor','docker exec -i openarm-teach-temporal python3 -u /teach/temporal_input.py leased-preview']


def running(version, teaching=False):
    name, label = (('openarm-teach-rviz', 'org.openarm.teach.config') if teaching else
                   ('laiting-openarm-cod-rviz', 'org.openarm.trial.version'))
    probe = subprocess.run(['docker','inspect','-f',
        '{{.State.Running}} {{index .Config.Labels "'+label+'"}}',name],
        capture_output=True, text=True, timeout=5)
    return probe.returncode == 0 and probe.stdout.strip() == 'true '+version


def transfer(folder, version, teaching=False):
    process = subprocess.Popen(SSH, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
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
                (folder/'incoming').write_bytes(buffer[4:4+size])
                os.replace(folder/'incoming', folder/'latest')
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


def main(folder, version, teaching=False):
    with (folder/'receiver.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        while running(version, teaching):
            if not transfer(folder,version,teaching):
                break
            time.sleep(1.)


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2], sys.argv[3:] == ['--teach'])
