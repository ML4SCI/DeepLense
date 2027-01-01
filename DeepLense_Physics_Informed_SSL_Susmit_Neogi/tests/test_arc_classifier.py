from __future__ import annotations

import importlib
import sys
import tempfile
import types
import unittest
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _import_classifier():
    try:
        return importlib.import_module('experiments.arc_features.classifier'), True
    except ModuleNotFoundError:
        stubbed = {}
        for name in ('numpy', 'torch', 'torch.nn', 'torch.optim', 'torch.utils', 'torch.utils.data', 'tqdm'):
            if name not in sys.modules:
                stubbed[name] = types.ModuleType(name)

        if 'torch' in stubbed:
            stubbed['torch'].cuda = types.SimpleNamespace(is_available=lambda: False)
            stubbed['torch'].no_grad = lambda: (lambda fn: fn)
            stubbed['torch'].Tensor = object
            stubbed['torch'].nn = stubbed['torch.nn']
            stubbed['torch'].optim = stubbed['torch.optim']
            stubbed['torch'].utils = stubbed['torch.utils']
        if 'torch.nn' in stubbed:
            stubbed['torch.nn'].Module = object
        if 'torch.utils' in stubbed:
            stubbed['torch.utils'].data = stubbed['torch.utils.data']
        if 'torch.utils.data' in stubbed:
            stubbed['torch.utils.data'].Dataset = object
            stubbed['torch.utils.data'].DataLoader = object
        if 'tqdm' in stubbed:
            stubbed['tqdm'].tqdm = lambda x, **kwargs: x

        sys.modules.update(stubbed)
        try:
            return importlib.import_module('experiments.arc_features.classifier'), False
        finally:
            for name in stubbed:
                sys.modules.pop(name, None)


classifier, HAS_ML_DEPS = _import_classifier()


class TestSampleStratified(unittest.TestCase):
    def _make_samples(self, counts: dict[int, int]) -> list[tuple[Path, int]]:
        samples: list[tuple[Path, int]] = []
        for class_idx, count in sorted(counts.items()):
            for i in range(count):
                samples.append((Path(f'class_{class_idx}/img_{i:03d}.npy'), class_idx))
        return samples

    def test_balanced_subset_retains_all_classes(self) -> None:
        samples = self._make_samples({0: 30, 1: 30, 2: 30})
        for max_samples in (20, 45):
            subset = classifier.sample_stratified(samples, max_samples=max_samples)
            self.assertEqual(len(subset), max_samples)
            counts = Counter(label for _, label in subset)
            self.assertEqual(set(counts.keys()), {0, 1, 2})

    def test_imbalanced_subset_preserves_proportions(self) -> None:
        samples = self._make_samples({0: 60, 1: 30, 2: 10})
        subset = classifier.sample_stratified(samples, max_samples=20)
        self.assertEqual(len(subset), 20)
        counts = Counter(label for _, label in subset)
        self.assertEqual(set(counts.keys()), {0, 1, 2})
        self.assertGreater(counts[0], counts[1])
        self.assertGreater(counts[1], counts[2])

    def test_max_samples_smaller_than_num_classes(self) -> None:
        samples = self._make_samples({0: 10, 1: 10, 2: 10})
        subset = classifier.sample_stratified(samples, max_samples=2)
        self.assertEqual(len(subset), 2)
        self.assertEqual(len({label for _, label in subset}), 2)

    def test_deterministic_and_invalid_max_samples(self) -> None:
        samples = self._make_samples({0: 15, 1: 15, 2: 15})
        self.assertEqual(
            classifier.sample_stratified(samples, max_samples=12, seed=42),
            classifier.sample_stratified(samples, max_samples=12, seed=42),
        )
        with self.assertRaises(ValueError):
            classifier.sample_stratified(samples, max_samples=0)

    @unittest.skipUnless(HAS_ML_DEPS, 'torch and numpy are required for dataloader integration test')
    def test_build_dataloaders_max_samples_keeps_all_classes(self) -> None:
        import numpy as np

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for split in ('train', 'val'):
                for class_name in ('axion', 'cdm', 'no_sub'):
                    class_dir = root / 'Model_IV' / split / class_name
                    class_dir.mkdir(parents=True, exist_ok=True)
                    for idx in range(10):
                        np.save(class_dir / f'{idx}.npy', np.zeros((16, 16), dtype=np.float32))

            train_loader, val_loader, class_to_idx = classifier.build_dataloaders(
                root=str(root),
                batch_size=8,
                num_workers=0,
                max_samples=9,
            )
            self.assertEqual(set(class_to_idx.keys()), {'axion', 'cdm', 'no_sub'})
            train_labels = {label for _, label in train_loader.dataset.samples}
            val_labels = {label for _, label in val_loader.dataset.samples}
            self.assertEqual(train_labels, {0, 1, 2})
            self.assertEqual(val_labels, {0, 1, 2})


if __name__ == '__main__':
    unittest.main()
