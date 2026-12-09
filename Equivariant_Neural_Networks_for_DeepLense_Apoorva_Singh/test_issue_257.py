import os
import tempfile
import unittest

import numpy as np
import torch

from evaluation_utils import class_indices, labels_to_one_hot, load_model_checkpoint
from resnet_model import resnet18, resnet50


class TestIssue257Fixes(unittest.TestCase):
    def test_resnet_factories_construct_and_run(self):
        for factory in (resnet18, resnet50):
            model = factory(num_classes=5).eval()
            with torch.no_grad():
                output = model(torch.zeros(1, 1, 64, 64))
            self.assertEqual(tuple(output.shape), (1, 5))

    def test_checkpoint_load_maps_weights_to_requested_device(self):
        source = torch.nn.Linear(2, 3)
        target = torch.nn.Linear(2, 3)
        with tempfile.TemporaryDirectory() as root:
            run_dir = os.path.join(root, 'run')
            os.makedirs(run_dir)
            torch.save(source.state_dict(), os.path.join(run_dir, 'best-model-parameters.pt'))

            load_model_checkpoint(target, root, 'run', torch.device('cpu'))

        for source_parameter, target_parameter in zip(source.parameters(), target.parameters()):
            torch.testing.assert_close(source_parameter, target_parameter)

    def test_class_count_controls_roc_labels_and_confusion_matrix_indices(self):
        labels = np.array([0, 2, 4])
        encoded = labels_to_one_hot(labels, 5)
        self.assertEqual(encoded.shape, (3, 5))
        np.testing.assert_array_equal(encoded.sum(axis=0), [1, 0, 1, 0, 1])
        self.assertEqual(class_indices(5), [0, 1, 2, 3, 4])


if __name__ == '__main__':
    unittest.main()
