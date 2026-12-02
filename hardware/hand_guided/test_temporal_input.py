import io
from pathlib import Path
import tempfile
import time
import unittest

from rclpy.serialization import serialize_message
from sensor_msgs.msg import CameraInfo, CompressedImage

from temporal_input import FRAME, HEADER, MAGIC, LIMITS, accept, load_frame, read_frame


def rgbd(tick, depth_delta=0, frame=FRAME):
    messages = [CompressedImage(format='jpeg',data=b'color'), CompressedImage(format='png',data=b'depth'), CameraInfo(width=640)]
    for msg, t in zip(messages, (tick, tick+depth_delta, tick)):
        msg.header.frame_id = frame
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(t, 10**9)
    data = [serialize_message(msg) for msg in messages]
    return HEADER.pack(MAGIC, tick, *map(len, data))+b''.join(data)


class TemporalInputTest(unittest.TestCase):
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
