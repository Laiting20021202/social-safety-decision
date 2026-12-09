"""One Temporal stream: Thor first, then the local GPU if startup fails."""

import json
import os
import queue
import signal
import subprocess
import threading
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace

import station


def selected_backend():
    value = os.getenv('OPENARM_TEMPORAL_BACKEND')
    if value is None:
        config = Path(os.getenv('XDG_CONFIG_HOME', Path.home() / '.config')) / 'openarm/temporal-backend'
        value = config.read_text().strip() if config.exists() else 'auto'
    if value not in ('auto', 'thor', 'local'):
        raise ValueError('OPENARM_TEMPORAL_BACKEND must be auto, thor or local')
    return value


def release_isaac():
    stopped = []
    for process in Path('/proc').glob('[0-9]*'):
        try:
            if process.stat().st_uid != os.getuid():
                continue
            executable = os.readlink(process / 'exe')
            if 'isaac' not in executable.lower():
                continue
            if Path(executable).name != 'kit' and 'libomni.kit.app.plugin.so' not in (process / 'maps').read_text():
                continue
            os.kill(int(process.name), signal.SIGINT)
            stopped.append(process)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    deadline = time.monotonic() + 6
    while any(p.exists() for p in stopped):
        if time.monotonic() >= deadline:
            raise RuntimeError('Isaac 尚未結束，無法確認本機 GPU 已釋出。')
        time.sleep(.1)
    print('LOCAL_TEMPORAL Isaac stopped:', [p.name for p in stopped], flush=True)


def stop(process):
    if process.poll() is not None:
        return
    try:
        process.stdin.close()
        process.wait(timeout=3)
    except (BrokenPipeError, subprocess.TimeoutExpired):
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=3)


def read(stream, timeout=10):
    try:
        line = stream.lines.get(timeout=timeout)
    except queue.Empty as exc:
        raise TimeoutError(f'{stream.backend} Temporal stream timed out') from exc
    if not line:
        raise RuntimeError(f'{stream.backend} Temporal stream ended')
    return line


def start(stack, folder, mode, backend):
    if backend == 'thor':
        from sim3d.thor import command
        cmd = stack.enter_context(command(folder, mode))
    else:
        release_isaac()
        cmd = [*station.gpu_command(folder), '-i', station.IMAGE, mode]
    process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    stack.callback(stop, process)
    stream = SimpleNamespace(process=process, lines=queue.Queue(maxsize=4), backend=backend, reference=None)

    def receive():
        for line in iter(process.stdout.readline, b''):
            if len(line) > 4_000_000:
                break
            stream.lines.put(line)
        stream.lines.put(b'')

    threading.Thread(target=receive, daemon=True).start()
    deadline = time.monotonic() + 90
    while True:
        line = read(stream, max(.01, deadline - time.monotonic()))
        if line.startswith(b'TEMPORAL_REFERENCE '):
            stream.reference = json.loads(line.split(b' ', 1)[1])
        elif line.startswith(b'TEMPORAL_ANCHOR '):
            print(line.decode().strip(), flush=True)
        elif line.strip() == b'TEMPORAL_READY':
            if mode == '--stream' and stream.reference is None:
                raise ValueError('Missing capture-bound metric reference')
            print(f'TEMPORAL_BACKEND {backend} ready', flush=True)
            return stream


@contextmanager
def worker(folder, mode):
    backend = selected_backend()
    for selected in (('thor', 'local') if backend == 'auto' else (backend,)):
        with ExitStack() as stack:
            try:
                stream = start(stack, folder, mode, selected)
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                if backend != 'auto' or selected == 'local':
                    raise
                print(f'TEMPORAL_FALLBACK Thor startup failed: {exc}', flush=True)
                continue
            yield stream
            return


if __name__ == '__main__':
    print(selected_backend())
