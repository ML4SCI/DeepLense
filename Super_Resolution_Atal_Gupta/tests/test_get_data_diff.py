import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def test_import_get_data_diff_has_no_top_level_io_side_effects():
    """Importing get_data_diff must succeed even when ./pairs is absent from CWD."""
    import get_data_diff

    assert hasattr(get_data_diff, "parse_pair_filename")
    assert hasattr(get_data_diff, "build_paired_dataset")


def test_parse_pair_filename_handles_underscores_in_parent_directory(tmp_path):
    import get_data_diff

    sample_path = tmp_path / "sr_pairs_dir" / "42_cdm_hsc.npy"
    index, label, source = get_data_diff.parse_pair_filename(sample_path)
    assert (index, label, source) == (42, "cdm", "hsc")

    assert get_data_diff.parse_pair_filename("10_axion.npy") is None

    with pytest.raises(ValueError):
        get_data_diff.parse_pair_filename("bad_cdm_hsc.npy")


def test_preprocess_image_supports_chw_object_and_constant_arrays():
    import get_data_diff

    chw = np.random.rand(1, 32, 32).astype(np.float32) + 0.1
    hr = get_data_diff.preprocess_image(chw, (128, 128))
    assert hr.shape == (1, 128, 128)
    assert hr.dtype == np.float32
    assert np.isfinite(hr).all()

    zero = np.zeros((32, 32), dtype=np.float32)
    lr_zero = get_data_diff.preprocess_image(zero, (64, 64))
    assert lr_zero.shape == (1, 64, 64)
    assert np.isfinite(lr_zero).all()
    assert np.allclose(lr_zero, -1.0)


def test_build_paired_dataset_aligns_by_index_and_filters_nan_in_both_lr_and_hr(tmp_path):
    import get_data_diff

    pairs_dir = tmp_path / "my_sr_pairs"
    pairs_dir.mkdir()

    # Index 0: unpaired HR only (must be excluded so indices 1 and 2 remain aligned)
    np.save(pairs_dir / "0_cdm_hsc.npy", np.ones((32, 32), dtype=np.float32))

    # Index 1: valid pair, distinct label & patterns
    np.save(pairs_dir / "1_axion_hsc.npy", np.arange(32 * 32, dtype=np.float32).reshape(1, 32, 32))
    np.save(pairs_dir / "1_axion_hst.npy", np.arange(16 * 16, dtype=np.float32).reshape(16, 16))

    # Index 2: HR is clean, LR has NaN -> entire pair must be filtered out
    np.save(pairs_dir / "2_vortex_hsc.npy", np.ones((32, 32), dtype=np.float32))
    bad_lr = np.ones((16, 16), dtype=np.float32)
    bad_lr[0, 0] = np.nan
    np.save(pairs_dir / "2_vortex_hst.npy", bad_lr)

    # Index 3: HR has NaN, LR is clean -> entire pair must be filtered out
    bad_hr = np.ones((32, 32), dtype=np.float32)
    bad_hr[1, 1] = np.nan
    np.save(pairs_dir / "3_cdm_hsc.npy", bad_hr)
    np.save(pairs_dir / "3_cdm_hst.npy", np.ones((16, 16), dtype=np.float32))

    # Index 4: valid pair with mismatched label between hsc and hst -> keep only matching labels or consistent alignment
    np.save(pairs_dir / "4_no_sub_hsc.npy", np.linspace(0, 1, 32 * 32, dtype=np.float32).reshape(32, 32))
    np.save(pairs_dir / "4_no_sub_hst.npy", np.linspace(0, 1, 16 * 16, dtype=np.float32).reshape(16, 16))

    hr, lr, hr_labels, lr_labels = get_data_diff.build_paired_dataset(pairs_dir)

    assert hr.shape == (2, 1, 128, 128)
    assert lr.shape == (2, 1, 64, 64)
    assert list(hr_labels) == ["axion", "no_sub"]
    assert list(lr_labels) == ["axion", "no_sub"]
    assert np.isfinite(hr).all()
    assert np.isfinite(lr).all()


def test_build_paired_dataset_missing_dir_raises(tmp_path):
    import get_data_diff

    with pytest.raises(FileNotFoundError):
        get_data_diff.build_paired_dataset(tmp_path / "nonexistent_pairs")


def test_preprocess_rejects_unsupported_shapes():
    import get_data_diff

    with pytest.raises(ValueError, match="single-channel"):
        get_data_diff.preprocess_image(np.ones((3, 16, 16), dtype=np.float32), (64, 64))
    with pytest.raises(ValueError, match="2D image"):
        get_data_diff.preprocess_image(np.ones((16,), dtype=np.float32), (64, 64))


def test_main_cli_and_plot_edge_cases(tmp_path):
    import get_data_diff

    pairs_dir = tmp_path / "pairs_with_underscore"
    pairs_dir.mkdir()
    save_dir = tmp_path / "out_arrays"

    for i in range(3):
        np.save(pairs_dir / f"{i}_cdm_hsc.npy", np.random.rand(32, 32).astype(np.float32))
        np.save(pairs_dir / f"{i}_cdm_hst.npy", np.random.rand(16, 16).astype(np.float32))

    # End-to-end CLI execution without display or index-30 crash
    get_data_diff.main(
        [
            "--pairs-dir",
            str(pairs_dir),
            "--no-plot",
            "--save-dir",
            str(save_dir),
            "--train-split",
            "2",
        ]
    )

    assert np.load(save_dir / "train_HR.npy").shape == (2, 1, 128, 128)
    assert np.load(save_dir / "test_HR.npy").shape == (1, 1, 128, 128)
    assert np.load(save_dir / "train_LR.npy").shape == (2, 1, 64, 64)
    assert np.load(save_dir / "test_LR.npy").shape == (1, 1, 64, 64)

    hr, lr, _, _ = get_data_diff.build_paired_dataset(pairs_dir, null_indices={1})
    assert hr.shape == (2, 1, 128, 128)
    get_data_diff.plot_sample_pair(hr, lr, idx=0, show=False)

    with pytest.raises(IndexError):
        get_data_diff.plot_sample_pair(hr, lr, idx=5, show=False)

