
import numpy as np
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from rclpy.time import Time
from rclpy.serialization import serialize_message
from sensor_msgs.msg import CompressedImage
from temporal_packet import encode, decode

from temporal_bridge import BASE, LAYERS, RGBDisplay, TemporalBridge, display_frame


class TemporalFrames(unittest.TestCase):
    def test_rgb_preview_preserves_camera_data_and_stamp_once_per_fresh_frame(self):
        now = 10_000_000_000
        with tempfile.TemporaryDirectory() as tmp, patch('temporal_bridge.time.time_ns', return_value=now):
            preview = RGBDisplay(Mock(), tmp)
            preview.publishers = {k: Mock() for k in ('chest','left')}
            for key, age in [('chest', .1), ('left', 3.)]:
                msg = CompressedImage(format='jpeg', data=b'camera bytes')
                msg.header.frame_id = key+'_color_optical_frame'
                msg.header.stamp = Time(nanoseconds=now-int(age*1e9)).to_msg()
                (Path(tmp)/(key+'-rgb')).write_bytes(serialize_message(msg))
            preview.read()
            preview.read()
            preview.publishers['left'].publish.assert_not_called()
            pub = preview.publishers['chest'].publish
            pub.assert_called_once()
            image = pub.call_args.args[0]
            self.assertEqual((image.header.frame_id,Time.from_msg(image.header.stamp).nanoseconds,
                              bytes(image.data)), ('chest_color_optical_frame',now-100_000_000,b'camera bytes'))

    def test_publish_only_one_complete_current_inference_and_keep_empty_classes(self):
        bridge = TemporalBridge(Mock(), 'world', '/unused')
        bridge.publishers = {k: Mock() for k in LAYERS}
        now = 10_000_000_000
        surface = np.array([[.17643,-.2215,.08375], [.1669,.1001,.1192]])
        colors = np.array([[255,12,0],[10,29,65]], 'u1')
        fixtures = np.array([[.204,.103,.126]])
        pouches = np.empty((0,3))
        def frame(stamp):
            return encode(stamp, surface, colors, fixtures, pouches)
        with patch('temporal_bridge.time.time_ns',return_value=now):
            stale = frame(now-2_000_000_000)
            bridge.receive(stale)
            invalid = frame(now-300_000_000)
            invalid = invalid[:-5]
            bridge.receive(invalid)
            self.assertFalse(any(p.publish.called for p in bridge.publishers.values()))
            current = frame(now-200_000_000)
            bridge.receive(current)
            bridge.receive(current)
            for key, coordinates in zip(LAYERS,(surface,fixtures,pouches)):
                pub = bridge.publishers[key].publish
                pub.assert_called_once()
                output = pub.call_args.args[0]
                self.assertEqual((output.header.frame_id, Time.from_msg(output.header.stamp).nanoseconds, output.width),
                                 ('world',now-200_000_000,len(coordinates)))
                points = np.frombuffer(output.data, '<f4').reshape(-1,4)
                np.testing.assert_allclose(points[:,:3], coordinates, atol=.000501)
                if key == 'surface':
                    self.assertEqual(points[:,3].view('<u4').tolist(), [0xff0c00,0x0a1d41])
            empty = frame(now)
            empty += b'extra'
            with self.assertRaises(ValueError):
                decode(empty)

    def test_world_frame_requires_a_verified_fixed_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder)/'arm.urdf'
            for offset, expected in [('0 0 0','world'), ('0 .03 0',BASE)]:
                model.write_text(f'<robot><joint type="fixed"><parent link="world"/><child link="{BASE}"/>'
                                 f'<origin xyz="{offset}"/></joint></robot>')
                self.assertEqual(display_frame(model), expected)
