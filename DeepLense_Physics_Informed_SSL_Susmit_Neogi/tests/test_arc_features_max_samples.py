"""Regression tests for --max-samples in experiments/arc_features/classifier.py.

Run from the DeepLense_Physics_Informed_SSL_Susmit_Neogi directory:

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.arc_features.classifier import (
    ArcFeatureDataset,
    build_dataloaders,
    stratified_max_samples,
)

CLASSES = ('axion', 'cdm', 'no_sub')


def write_split(root: Path, split: str, per_class: dict[str, int]) -> None:
    rng = np.random.default_rng(123)
    for class_name, count in per_class.items():
        class_dir = root / 'Model_IV' / split / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            np.save(class_dir / f'{i:04d}.npy', rng.random((16, 16)).astype(np.float32))


def class_counts(samples) -> Counter:
    return Counter(label for _, label in samples)


class StratifiedMaxSamplesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.samples = (
            [(Path(f'axion/{i}.npy'), 0) for i in range(30)]
            + [(Path(f'cdm/{i}.npy'), 1) for i in range(30)]
            + [(Path(f'no_sub/{i}.npy'), 2) for i in range(30)]
        )

    def test_every_class_is_kept(self) -> None:
        for cap in (45, 30, 20, 3):
            with self.subTest(cap=cap):
                subset = stratified_max_samples(self.samples, cap)
                self.assertEqual(len(subset), cap)
                self.assertEqual(set(class_counts(subset)), {0, 1, 2})

    def test_class_proportions_are_preserved(self) -> None:
        samples = (
            [(Path(f'a/{i}'), 0) for i in range(60)]
            + [(Path(f'b/{i}'), 1) for i in range(30)]
            + [(Path(f'c/{i}'), 2) for i in range(10)]
        )
        self.assertEqual(class_counts(stratified_max_samples(samples, 20)), Counter({0: 12, 1: 6, 2: 2}))
        self.assertEqual(class_counts(stratified_max_samples(self.samples, 45)), Counter({0: 15, 1: 15, 2: 15}))

    def test_cap_smaller_than_number_of_classes(self) -> None:
        for cap in (1, 2):
            with self.subTest(cap=cap):
                subset = stratified_max_samples(self.samples, cap)
                self.assertEqual(len(subset), cap)
                self.assertEqual(len(class_counts(subset)), cap)
        self.assertEqual(stratified_max_samples(self.samples, 0), [])

    def test_deterministic_and_subset_of_input(self) -> None:
        first = stratified_max_samples(self.samples, 20)
        second = stratified_max_samples(self.samples, 20)
        self.assertEqual(first, second)
        self.assertTrue(set(first) <= set(self.samples))
        self.assertEqual(len(set(first)), len(first))

    def test_cap_at_least_dataset_size_returns_everything(self) -> None:
        self.assertEqual(stratified_max_samples(self.samples, len(self.samples)), self.samples)
        self.assertEqual(stratified_max_samples(self.samples, 1000), self.samples)

    def test_negative_cap_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            stratified_max_samples(self.samples, -1)

    def test_small_class_is_not_over_allocated(self) -> None:
        samples = [(Path(f'a/{i}'), 0) for i in range(50)] + [(Path('b/0'), 1)]
        subset = stratified_max_samples(samples, 40)
        self.assertEqual(len(subset), 40)
        self.assertEqual(class_counts(subset)[1], 1)


class BuildDataloadersMaxSamplesTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        counts = {name: 30 for name in CLASSES}
        write_split(self.root, 'train', counts)
        write_split(self.root, 'val', counts)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _labels(self, loader) -> Counter:
        return Counter(label for _, label in loader.dataset.samples)

    def test_without_max_samples_all_samples_are_used(self) -> None:
        train_loader, val_loader, class_to_idx = build_dataloaders(str(self.root), batch_size=8, num_workers=0)
        self.assertEqual(class_to_idx, {'axion': 0, 'cdm': 1, 'no_sub': 2})
        full_train = ArcFeatureDataset(str(self.root), split='train').samples
        self.assertEqual(train_loader.dataset.samples, full_train)
        self.assertEqual(len(val_loader.dataset), 90)

    def test_max_samples_keeps_all_classes_in_train_and_val(self) -> None:
        for cap in (45, 20):
            with self.subTest(cap=cap):
                train_loader, val_loader, _ = build_dataloaders(
                    str(self.root), batch_size=8, num_workers=0, max_samples=cap
                )
                for loader in (train_loader, val_loader):
                    self.assertEqual(len(loader.dataset), cap)
                    self.assertEqual(self._labels(loader), Counter({0: cap // 3 + (1 if cap % 3 else 0),
                                                                    1: cap // 3 + (1 if cap % 3 == 2 else 0),
                                                                    2: cap // 3}))

    def test_capped_loaders_yield_batches_on_cpu(self) -> None:
        train_loader, val_loader, _ = build_dataloaders(
            str(self.root), batch_size=8, num_workers=0, max_samples=20
        )
        seen = set()
        total = 0
        for features, labels in val_loader:
            self.assertEqual(features.shape[1], 65)
            seen.update(labels.tolist())
            total += labels.shape[0]
        self.assertEqual(total, 20)
        self.assertEqual(seen, {0, 1, 2})
        features, labels = next(iter(train_loader))
        self.assertEqual(features.shape[0], labels.shape[0])


if __name__ == '__main__':
    unittest.main()
