import argparse
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def test_custom_dataset_loads_nested_and_single_channel_npy_safely(tmp_path):
    """CustomDataset must resolve multi-segment paths, (1, H, W) arrays, and zero images."""
    from dataset import CustomDataset

    train_cdm = tmp_path / "Model_F" / "train" / "cdm"
    train_no_sub = tmp_path / "Model_F" / "train" / "no_sub"
    train_cdm.mkdir(parents=True)
    train_no_sub.mkdir(parents=True)

    # Non-directory stray file in train/ must be ignored safely
    (tmp_path / "Model_F" / "train" / ".DS_Store").write_text("junk", encoding="utf-8")

    # (1, H, W) grayscale .npy image and constant zero 2D image
    np.save(train_cdm / "lens_chw.npy", np.random.rand(1, 32, 32).astype(np.float32) + 0.05)
    np.save(train_no_sub / "blank.npy", np.zeros((32, 32), dtype=np.float32))

    ds = CustomDataset(str(tmp_path / "Model_F"), mode="train")
    assert ds.class_to_idx == {"cdm": 0, "no_sub": 1}
    assert len(ds) == 2

    img0, lbl0 = ds[0]
    assert isinstance(img0, Image.Image)
    assert img0.size == (32, 32)
    assert lbl0 == 0

    img1, lbl1 = ds[1]
    assert isinstance(img1, Image.Image)
    assert np.asarray(img1).sum() == 0
    assert lbl1 == 1


def test_custom_dataset_handles_negative_pixels_rgb_and_invalid_inputs(tmp_path):
    """CustomDataset must normalize negative-min inputs cleanly and validate bad modes/shapes."""
    from dataset import CustomDataset

    val_cls = tmp_path / "Model_J" / "val" / "vortex"
    val_cls.mkdir(parents=True)

    neg_img = np.linspace(-10.0, 10.0, 32 * 32, dtype=np.float32).reshape(32, 32, 1)
    rgb_img = np.random.rand(3, 32, 32).astype(np.float32)
    np.save(val_cls / "a_neg.npy", neg_img)
    np.save(val_cls / "b_rgb.npy", rgb_img)

    ds = CustomDataset(str(tmp_path / "Model_J"), mode="test")
    assert ds.class_to_idx == {"vortex": 0}
    img_neg, lbl = ds[0]
    arr_neg = np.asarray(img_neg)
    assert lbl == 0
    assert arr_neg.min() == 0 and arr_neg.max() == 255

    img_rgb, _ = ds[1]
    assert img_rgb.size == (32, 32)

    bad_dir = tmp_path / "BadShape" / "train" / "cdm"
    bad_dir.mkdir(parents=True)
    np.save(bad_dir / "bad.npy", np.array([1.0, 2.0, 3.0], dtype=np.float32))
    bad_ds = CustomDataset(str(tmp_path / "BadShape"), mode="train")
    with pytest.raises(ValueError, match="2D or 3D"):
        _ = bad_ds[0]

    with pytest.raises(ValueError, match="Unsupported mode"):
        CustomDataset(str(tmp_path / "Model_J"), mode="val")

    with pytest.raises(FileNotFoundError, match="Split directory not found"):
        CustomDataset(str(tmp_path / "DoesNotExist"), mode="train")


def test_main_helpers_import_device_fallback_cli_bool_and_transforms(monkeypatch, tmp_path):
    """Importing main must not execute training; get_device/CLI/transforms must work on CPU."""
    import main as eq_main

    # 1. get_device(use_cuda=True) must fall back to CPU cleanly when CUDA is unavailable
    monkeypatch.setattr(eq_main.torch.cuda, "is_available", lambda: False)
    dev = eq_main.get_device(use_cuda=True)
    assert dev == torch.device("cpu")
    assert eq_main.get_device(use_cuda=False) == torch.device("cpu")

    # 2. --use_cuda False / --use_CNN False must parse booleans properly
    parser = eq_main.get_parser()
    parsed = parser.parse_args(["--use_cuda", "False", "--use_CNN", "False"])
    assert parsed.use_cuda is False
    assert parsed.use_CNN is False

    with pytest.raises(argparse.ArgumentTypeError):
        eq_main._str_to_bool("maybe")

    # 3. init_logging_handler must copy main.py instead of failing on missing general_code.py
    log_dir = tmp_path / "logs"
    logger = eq_main.init_logging_handler(str(log_dir), "run_001")
    assert logger is not None
    assert (log_dir / "run_001" / "code.py").is_file()

    # 4. build_transforms must support modern torchvision and transform dataset samples cleanly
    from dataset import CustomDataset

    sample_dir = tmp_path / "images_f" / "train" / "cdm"
    sample_dir.mkdir(parents=True)
    np.save(sample_dir / "sample.npy", np.random.rand(1, 140, 140).astype(np.float32) + 0.1)

    tr_eq, te_eq = eq_main.build_transforms(use_cnn=False)
    ds_tr = CustomDataset(str(tmp_path / "images_f") + "/", mode="train", transform=tr_eq)
    ds_te = CustomDataset(str(tmp_path / "images_f") + "/", mode="train", transform=te_eq)

    out_tr, _ = ds_tr[0]
    out_te, _ = ds_te[0]
    assert out_tr.shape == (1, 129, 129)
    assert out_te.shape == (1, 129, 129)
