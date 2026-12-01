import unittest
from copy import deepcopy
from unittest.mock import patch

from ensure_image import ensure_image


class ImageSetupTests(unittest.TestCase):
    def setUp(self):
        self.tag = 'laiting-openarm-test:humble'
        self.source = {
            'Id': 'sha256:' + '1' * 64, 'RepoTags': [self.tag],
            'Os': 'linux', 'Architecture': 'amd64', 'Config': {'Env': ['ROS_DOMAIN_ID=0']},
            'RootFS': {'Type': 'layers', 'Layers': ['sha256:' + '2' * 64, 'sha256:' + '3' * 64]},
        }
        self.destination = dict(self.source, Id='sha256:' + '4' * 64)

    def test_different_store_ids_reuse_same_contents_and_return_destination_id(self):
        with patch('ensure_image.inspect_image', side_effect=[self.source, self.destination]), \
                patch('ensure_image.subprocess.run') as transfer:
            self.assertEqual(ensure_image(self.tag, ['ssh', 'nuc']), self.destination['Id'])
            transfer.assert_not_called()

    def test_recheck_updated_tag_after_loading(self):
        old = dict(self.destination, Config={'Env': ['ROS_DOMAIN_ID=88']})
        with patch('ensure_image.inspect_image', side_effect=[self.source, old, None, self.destination]), \
                patch('ensure_image.subprocess.run') as transfer:
            self.assertEqual(ensure_image(self.tag, ['ssh', 'nuc']), self.destination['Id'])
            transfer.assert_called_once()

    def test_mismatched_import_is_rejected_before_returning_an_id(self):
        wrong_layers = deepcopy(self.destination)
        wrong_layers['RootFS']['Layers'].reverse()
        wrong_config = dict(self.destination, Config={'Cmd': ['different']})
        wrong_platform = dict(self.destination, Architecture='arm64')
        for loaded in (None, wrong_layers, wrong_config, wrong_platform):
            with self.subTest(loaded=loaded), \
                    patch('ensure_image.inspect_image', side_effect=[self.source, None, None, loaded]), \
                    patch('ensure_image.subprocess.run'), self.assertRaisesRegex(RuntimeError, 'after transfer'):
                ensure_image(self.tag, ['ssh', 'nuc'])


if __name__ == '__main__':
    unittest.main()
