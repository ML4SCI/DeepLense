import argparse
import os
from pathlib import Path
from typing import Optional, Set, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np


def parse_pair_filename(file_path: os.PathLike | str) -> Optional[Tuple[int, str, str]]:
    """Parse ``<index>_<label>_<source>.npy`` from the filename basename only."""
    stem = Path(file_path).stem
    parts = stem.split("_")
    if len(parts) == 2:
        return None
    if len(parts) < 3:
        raise ValueError(
            f"Expected '<index>_<label>_<source>.npy' filename, got {Path(file_path).name!r}."
        )
    index = int(parts[0])
    source = parts[-1]
    label = "_".join(parts[1:-1])
    return index, label, source


def _to_2d_float32(sample: np.ndarray) -> np.ndarray:
    """Normalize loaded image arrays (including ``(1, H, W)``/object arrays) to 2D float32."""
    arr = sample
    if isinstance(arr, np.ndarray) and arr.dtype == object:
        arr = arr[0]
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 3:
        if arr.shape[0] == 1:
            arr = arr[0]
        elif arr.shape[-1] == 1:
            arr = arr[:, :, 0]
        else:
            raise ValueError(f"Expected single-channel 2D/3D image array, got shape {arr.shape}.")
    elif arr.ndim != 2:
        raise ValueError(f"Expected 2D image array, got shape {arr.shape}.")
    return arr


def preprocess_image(sample: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """Scale image intensities into ``[-1, 1]`` and resize via bicubic interpolation."""
    arr = _to_2d_float32(sample)
    eps = np.float32(1e-7)
    arr_min = np.amin(arr)
    arr_max = np.amax(arr)
    scaled = (arr - arr_min) / (arr_max - arr_min + eps)
    resized = cv2.resize(scaled, target_size, interpolation=cv2.INTER_CUBIC)
    normalized = (2.0 * resized - 1.0).astype(np.float32)
    width, height = target_size
    return normalized.reshape(1, height, width)


def build_paired_dataset(
    pairs_dir: os.PathLike | str = "./pairs",
    null_indices: Optional[Set[int]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load, preprocess, align by pair index, and filter finite HR/LR lensing image pairs."""
    pairs_path = Path(pairs_dir)
    if not pairs_path.is_dir():
        raise FileNotFoundError(f"Pairs directory not found: {pairs_path}")

    excluded = null_indices or set()
    hr_map = {}
    lr_map = {}
    hr_labels_map = {}
    lr_labels_map = {}

    for file_path in sorted(pairs_path.iterdir()):
        if not file_path.is_file() or file_path.suffix != ".npy":
            continue
        parsed = parse_pair_filename(file_path)
        if parsed is None:
            continue
        index, label, source = parsed
        if index in excluded:
            continue

        if source == "hsc":
            sample = np.load(file_path, allow_pickle=True)
            hr_map[index] = preprocess_image(sample, (128, 128))
            hr_labels_map[index] = label
        elif source == "hst":
            sample = np.load(file_path, allow_pickle=True)
            lr_map[index] = preprocess_image(sample, (64, 64))
            lr_labels_map[index] = label

    common_indices = sorted(set(hr_map.keys()) & set(lr_map.keys()))
    valid_indices = [
        idx
        for idx in common_indices
        if np.isfinite(hr_map[idx]).all() and np.isfinite(lr_map[idx]).all()
    ]

    if not valid_indices:
        return (
            np.empty((0, 1, 128, 128), dtype=np.float32),
            np.empty((0, 1, 64, 64), dtype=np.float32),
            np.empty((0,), dtype=str),
            np.empty((0,), dtype=str),
        )

    hr = np.asarray([hr_map[idx] for idx in valid_indices], dtype=np.float32)
    lr = np.asarray([lr_map[idx] for idx in valid_indices], dtype=np.float32)
    hr_labels = np.asarray([hr_labels_map[idx] for idx in valid_indices])
    lr_labels = np.asarray([lr_labels_map[idx] for idx in valid_indices])
    return hr, lr, hr_labels, lr_labels


def plot_sample_pair(hr: np.ndarray, lr: np.ndarray, idx: int = 0, show: bool = True) -> None:
    """Plot a paired HR/LR lensing sample."""
    if len(hr) == 0 or len(lr) == 0:
        raise ValueError("Cannot plot from an empty paired dataset.")
    if idx < 0 or idx >= min(len(hr), len(lr)):
        raise IndexError(f"Sample index {idx} out of range for {min(len(hr), len(lr))} pairs.")

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 2)
    plt.imshow(hr[idx].squeeze())
    plt.title("High Resolution Sample")
    plt.colorbar()

    plt.subplot(1, 2, 1)
    plt.imshow(lr[idx].squeeze())
    plt.title("Low Resolution Sample")
    plt.colorbar()
    if show:
        plt.show()
    else:
        plt.close()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Build paired HSC (HR) and HST (LR) super-resolution datasets."
    )
    parser.add_argument("--pairs-dir", default="./pairs", help="Directory of paired .npy files.")
    parser.add_argument(
        "--sample-idx",
        type=int,
        default=None,
        help="Optional pair index to visualize (defaults to min(30, N - 1)).",
    )
    parser.add_argument("--no-plot", action="store_true", help="Skip plotting sample pair.")
    parser.add_argument(
        "--save-dir",
        default=None,
        help="Optional output directory to save train/test HR and LR .npy arrays.",
    )
    parser.add_argument(
        "--train-split",
        type=int,
        default=2880,
        help="Number of leading pairs saved into train_*.npy when --save-dir is set.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    hr, lr, hr_labels, lr_labels = build_paired_dataset(args.pairs_dir)

    print(hr.shape)
    print(lr.shape)
    print(hr_labels.shape)
    print(lr_labels.shape)

    if not args.no_plot and len(hr) > 0:
        idx = min(30, len(hr) - 1) if args.sample_idx is None else args.sample_idx
        plot_sample_pair(hr, lr, idx=idx, show=True)

    if args.save_dir is not None:
        save_path = Path(args.save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        split = args.train_split
        np.save(save_path / "train_HR.npy", hr[:split])
        np.save(save_path / "test_HR.npy", hr[split:])
        np.save(save_path / "train_LR.npy", lr[:split])
        np.save(save_path / "test_LR.npy", lr[split:])


if __name__ == "__main__":
    main()

