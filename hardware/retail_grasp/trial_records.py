"""Collect one staged NUC trial's evidence without starting or resuming it."""
import gzip
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time


RECORD = re.compile(r'[a-zA-Z0-9_-]+\.json|tracking\.jsonl|launch\.log|nuc-events\.log|host-exit|rgb-holds\.png')


def download(run, remote_dir, transport):
    command = (f'set -eo pipefail; cd -- {remote_dir}; '
               r"find . -maxdepth 1 -type f \( -name '*.json' -o -name tracking.jsonl "
               r"-o -name launch.log -o -name nuc-events.log -o -name host-exit -o -name rgb-holds.png \) "
               r"-print0 | tar czf - --null -T -")
    with tempfile.TemporaryDirectory(dir=run, prefix='.collect-') as tmp:
        stage = Path(tmp)
        archive = stage / 'records.tar.gz'
        with archive.open('wb') as stream:
            subprocess.run([*transport, command], stdin=subprocess.DEVNULL, stdout=stream, check=True)
        # The tar end marker can precede a missing gzip trailer after a disconnect.
        with gzip.open(archive) as stream:
            while stream.read(1024 * 1024):
                pass
        files = []
        with tarfile.open(archive, 'r:gz') as tar:
            for member in tar:
                name = member.name.removeprefix('./')
                if not member.isfile() or not RECORD.fullmatch(name):
                    raise ValueError(f'Unexpected NUC record {member.name!r}')
                path = stage / name
                with path.open('xb') as dest, tar.extractfile(member) as src:
                    shutil.copyfileobj(src, dest)
                files.append(path)
        if not any(p.name in ('nuc-events.log', 'initial.json', 'launch.log') for p in files):
            raise ValueError('NUC 尚無本輪執行紀錄')
        for path in files:
            os.replace(path, run / path.name)
        return len(files)


def collect(run, transport):
    remote_dir = (run / 'nuc-run.txt').read_text().strip()
    if not re.fullmatch(r'/tmp/cod-trial-[A-Za-z0-9]{8}', remote_dir):
        raise ValueError('NUC 紀錄路徑無效')
    for attempt in range(3):
        try:
            count = download(run, remote_dir, transport)
            break
        except (OSError, EOFError, tarfile.TarError, subprocess.CalledProcessError) as exc:
            if attempt == 2:
                raise
            print(f'第 {attempt + 1} 次取回紀錄失敗，將重試讀取。{exc}', file=sys.stderr, flush=True)
            time.sleep(attempt + 1)
    marker = run / 'host-exit'
    status = f'NUC 退出碼 {marker.read_text().strip()}' if marker.exists() else '尚無 NUC 最終退出碼'
    print(f'已取回 {count} 個紀錄檔，{status}。{run}')
    events = run / 'nuc-events.log'
    if events.is_file():
        with events.open(errors='replace') as stream:
            stop = next((line.rstrip() for line in stream if line.startswith('STOP:')), None)
        if stop:
            print(f'NUC 回報 {stop}')


if __name__ == '__main__':
    try:
        collect(Path(sys.argv[1]), sys.argv[2:])
    except (OSError, EOFError, ValueError, tarfile.TarError, subprocess.CalledProcessError) as exc:
        sys.exit(f'無法完整取回本輪紀錄。{exc}')
