import io
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from rclpy.serialization import serialize_message
from sensor_msgs.msg import CameraInfo, CompressedImage

from temporal_input import FRAME, HEADER, MAGIC, LIMITS, accept, leased_sender, load_frame, read_frame, transfer_once


def rgbd(tick, depth_delta=0, frame=FRAME):
    messages = [CompressedImage(format='jpeg',data=b'color'), CompressedImage(format='png',data=b'depth'), CameraInfo(width=640)]
    for msg, t in zip(messages, (tick, tick+depth_delta, tick)):
        msg.header.frame_id = frame
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(t, 10**9)
    data = [serialize_message(msg) for msg in messages]
    return HEADER.pack(MAGIC, tick, *map(len, data))+b''.join(data)


class TemporalInputTest(unittest.TestCase):
    def test_unreachable_or_unready_thor_never_starts_a_camera_sender(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp)/'sender-started'
            sender = [sys.executable, '-c', 'import pathlib,sys; pathlib.Path(sys.argv[1]).touch()', str(marker)]
            for response in ('', 'wrong'):
                receiver = [sys.executable, '-c', 'import sys; print(sys.argv[1], end="")', response]
                transfer_once(sender, receiver, lambda: True)
                self.assertFalse(marker.exists())

    def test_thor_readiness_and_heartbeat_forward_only_image_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)/'frame'
            receiver = [sys.executable, '-u', '-c', 'import pathlib,sys; print("R",end="",flush=True); '
                        'pathlib.Path(sys.argv[1]).write_bytes(sys.stdin.buffer.read(4))', str(output)]
            sender = [sys.executable, '-u', '-c', 'import sys,time; assert sys.stdin.buffer.read(1)==b"."; '
                      'sys.stdout.buffer.write(b"RGB1"); sys.stdout.buffer.flush(); time.sleep(2)']
            transfer_once(sender, receiver, lambda: True)
            self.assertEqual(output.read_bytes(), b'RGB1')

    def test_single_sender_and_silent_or_closed_ssh_release_an_idle_worker(self):
        folder = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'sender.lock'
            with path.open('a') as owner, patch('temporal_input.SENDER_LOCK', path), patch('temporal_input.while_connected') as launch:
                fcntl.flock(owner, fcntl.LOCK_EX)
                leased_sender()
                launch.assert_not_called()
            for ending in ('silence', 'eof', 'signal'):
                pidfile = Path(tmp)/ending
                worker = 'import os,pathlib,sys,time; pathlib.Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(30)'
                guard = ('import sys; from temporal_input import while_connected; '
                         'while_connected([sys.executable,"-c",sys.argv[1],sys.argv[2]],sys.stdin.buffer,.8)')
                with subprocess.Popen([sys.executable,'-c',guard,worker,str(pidfile)], cwd=folder, stdin=subprocess.PIPE) as proc:
                    try:
                        proc.stdin.write(b'.')
                        proc.stdin.flush()
                        end = time.monotonic()+2.
                        while not pidfile.exists() and time.monotonic()<end:
                            time.sleep(.02)
                        self.assertTrue(pidfile.exists())
                        if ending == 'eof':
                            proc.stdin.close()
                        elif ending == 'signal':
                            proc.terminate()
                        self.assertEqual(proc.wait(timeout=3), 0)
                        with self.assertRaises(ProcessLookupError):
                            os.kill(int(pidfile.read_text()), 0)
                    finally:
                        if proc.poll() is None:
                            proc.kill()

    def test_completed_triplets_keep_original_data_and_stamps(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'rgbd'
            tick = time.time_ns()
            payload = rgbd(tick)
            accept(io.BytesIO(payload+rgbd(tick-100_000_000)), p)
            self.assertEqual(p.read_bytes(), payload)
            mark, (color,depth,info) = load_frame(p, 0)
            self.assertEqual((bytes(color.data), bytes(depth.data), info.width),(b'color',b'depth',640))
            self.assertEqual(load_frame(p, mark), (mark,None))
            self.assertEqual(info.header.stamp.nanosec, tick%10**9)
            accept(io.BytesIO(rgbd(tick-2_000_000_000)),p)
            self.assertEqual(p.read_bytes(), payload)

    def test_dropped_connections_and_invalid_sizes_preserve_last_complete_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'rgbd'
            data = rgbd(time.time_ns())
            accept(io.BytesIO(data),p)
            for broken in (data[:5],data[:-1],HEADER.pack(MAGIC,5,LIMITS[0]+1,3,1)):
                with self.assertRaises((EOFError,ValueError)):
                    accept(io.BytesIO(broken),p)
                self.assertEqual(p.read_bytes(), data)
            self.assertIsNone(read_frame(io.BytesIO(b'')))
            self.assertEqual(list(p.parent.iterdir()),[p])

    def test_wrong_optical_frame_unsynchronized_or_extra_data_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'rgbd'
            tick=time.time_ns()
            for data in (rgbd(tick,frame='wrong'),rgbd(tick,depth_delta=26_000_000),rgbd(tick)+b'bad'):
                p.write_bytes(data)
                with self.assertRaises(ValueError):
                    load_frame(p,0)
