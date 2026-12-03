"""Camera recovery must preserve healthy cameras and exclude other launches."""
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from camera_domains import RGBDSamples, TOPICS
from chest_depth import CAMERAS, LAUNCH, NODE, camera_owner, configure


class SourceRecoveryTests(unittest.TestCase):
    def test_camera_owner_checks_serial_domain_and_single_child(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp)
            mount = proc/'mount'
            mount.touch()
            for key in ('self', '21', '22'):
                d = proc/key
                (d/'ns').mkdir(parents=True)
                (d/'ns/mnt').symlink_to(mount)
                (d/'environ').write_bytes(b'ROS_DOMAIN_ID=4\0')
            parent, child = proc/'21', proc/'22'
            (parent/'cmdline').write_bytes(b'\0'.join(map(os.fsencode, LAUNCH)))
            (parent/'task/21').mkdir(parents=True)
            children = parent/'task/21/children'
            children.write_text('22 ')
            config = proc/'params'
            config.write_text('/camera/camera1:\n  ros__parameters:\n    serial_no: "319522065801"\n')
            args = [NODE,'--ros-args','-r','__node:=camera1','-r','__ns:=/camera','--params-file',str(config)]
            (child/'cmdline').write_bytes(b'\0'.join(map(os.fsencode,args)))
            (child/'status').write_text('PPid: 21\n')
            self.assertEqual(camera_owner('camera1',CAMERAS['camera1'],proc),(21,22))
            self.assertIsNone(camera_owner('fixed_left',CAMERAS['fixed_left'],proc))
            with self.assertRaisesRegex(RuntimeError,'序號'):
                camera_owner('camera1',CAMERAS['fixed_left'],proc)
            children.write_text('22 23')
            with self.assertRaisesRegex(RuntimeError,'其他子程序'):
                camera_owner('camera1',CAMERAS['camera1'],proc)
            children.write_text('22')
            (child/'environ').write_bytes(b'ROS_DOMAIN_ID=88\0')
            with self.assertRaisesRegex(RuntimeError,'domain'):
                camera_owner('camera1',CAMERAS['camera1'],proc)

    def test_rgbd_needs_two_fresh_advancing_stamps_in_the_expected_frame(self):
        feeds = RGBDSamples(Mock(), 'd415', 'camera1')
        def push(ns, frame):
            stamp = SimpleNamespace(sec=ns//10**9, nanosec=ns%10**9)
            for _, suffix in TOPICS:
                feeds.receive(suffix, SimpleNamespace(header=SimpleNamespace(stamp=stamp, frame_id=frame)))
        with patch('camera_domains.time.time_ns', return_value=4_000_000_000):
            push(3_800_000_000, 'wrong_frame')
            push(3_900_000_000, feeds.frame)
            push(3_900_000_000, feeds.frame)
            self.assertFalse(feeds.ready())
            push(3_980_000_000, feeds.frame)
            self.assertTrue(feeds.ready())
        with patch('camera_domains.time.time_ns', return_value=12_000_000_000):
            self.assertFalse(feeds.ready())
            push(11_950_000_000, feeds.frame)
            self.assertFalse(feeds.ready())

    def test_rgb_only_chest_restarts_and_healthy_left_is_reused(self):
        node, chest, left = Mock(), Mock(), Mock()
        chest.ready.side_effect = [False, True]
        left.ready.return_value = True
        with patch('chest_depth.RGBDSamples', side_effect=[chest,left]), \
                patch('chest_depth.wait_for_samples', return_value=False), \
                patch('chest_depth.camera_owner', side_effect=[(21,22),None,(31,32),(41,42),(31,32)]), \
                patch('chest_depth.subprocess.check_output', return_value=' '.join(CAMERAS.values())), \
                patch('chest_depth.close_camera') as close, patch('chest_depth.start_camera') as start:
            configure(node)
            close.assert_called_once_with('camera1',CAMERAS['camera1'],(21,22))
            start.assert_called_once_with('camera1',CAMERAS['camera1'])
