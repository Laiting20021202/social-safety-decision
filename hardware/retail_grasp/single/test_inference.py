"""Fallback happens before streaming; a live failure never silently changes maps."""

import os
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from inference import selected_backend, worker
import station


class Backend(unittest.TestCase):
    def test_explicit_backend_overrides_the_workstation_choice(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, XDG_CONFIG_HOME=temp):
            p = Path(temp) / 'openarm/temporal-backend'
            p.parent.mkdir()
            p.write_text('local\n')
            with patch.dict(os.environ):
                os.environ.pop('OPENARM_TEMPORAL_BACKEND', None)
                self.assertEqual(selected_backend(), 'local')
                os.environ['OPENARM_TEMPORAL_BACKEND'] = 'thor'
                self.assertEqual(selected_backend(), 'thor')

    def test_survey_uses_this_captures_corrected_pose(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / 'data.npz').write_bytes(b'capture')
            pose = [[1, 0, 0, .1], [0, 1, 0, .2], [0, 0, 1, .3], [0, 0, 0, 1]]
            request = dict(capture_sha256=station.digest(folder / 'data.npz'),
                           chest=dict(base_from_chest=pose))
            (folder / 'request.json').write_text(json.dumps(request))
            self.assertEqual(json.loads(station.survey_file(folder).read_text())['base_from_camera'], pose)
            (folder / 'data.npz').write_bytes(b'other capture')
            with self.assertRaisesRegex(ValueError, 'different capture'):
                station.survey_file(folder)

    def test_unavailable_thor_starts_local_for_the_same_capture(self):
        capture = Path('/private/current-capture')
        with patch.dict(os.environ, OPENARM_TEMPORAL_BACKEND='auto'), \
                patch('inference.start', side_effect=[RuntimeError('no Thor'), SimpleNamespace(backend='local')]) as start:
            with worker(capture, '--stream') as stream:
                self.assertEqual(stream.backend, 'local')
        self.assertEqual([(c.args[1], c.args[2], c.args[3]) for c in start.call_args_list],
                         [(capture, '--stream', 'thor'), (capture, '--stream', 'local')])

    def test_a_running_stream_failure_propagates_without_fallback(self):
        with patch.dict(os.environ, OPENARM_TEMPORAL_BACKEND='auto'), \
                patch('inference.start', return_value=SimpleNamespace(backend='thor')) as start:
            with self.assertRaisesRegex(RuntimeError, 'lost current exposure'):
                with worker(Path('/capture'), '--stream'):
                    raise RuntimeError('lost current exposure')
        self.assertEqual(start.call_count, 1)

    def test_explicit_thor_does_not_silently_use_local(self):
        with patch.dict(os.environ, OPENARM_TEMPORAL_BACKEND='thor'), \
                patch('inference.start', side_effect=RuntimeError('unavailable')) as start:
            with self.assertRaisesRegex(RuntimeError, 'unavailable'), worker(Path('/capture'), '--stream'):
                pass
        self.assertEqual(start.call_count, 1)
