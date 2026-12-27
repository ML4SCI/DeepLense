import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUBPACKAGES = ("DC", "fGAN", "GAN", "RCAN", "sparse", "vanilla")


def _load_data_module(subpackage: str):
    module_path = PROJECT_ROOT / subpackage / "data.py"
    spec = importlib.util.spec_from_file_location(f"pisr_{subpackage}_data", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _populate_synthetic_dataset(root: Path, classes: list[str], aux: str = "_sim_"):
    for cls in classes:
        cls_dir = root / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        # Sample 0: constant tensor (triggers 0/0 in unguarded min-max scaling)
        np.save(cls_dir / f"{cls}{aux}0.npy", np.zeros((8, 8), dtype=np.float32))
        # Sample 1: non-constant tensor
        ramp = np.linspace(-2.0, 6.0, 64, dtype=np.float32).reshape(8, 8)
        np.save(cls_dir / f"{cls}{aux}1.npy", ramp)


def test_dc_dataset_returns_correct_class_labels_across_all_classes(tmp_path):
    _populate_synthetic_dataset(tmp_path, ["no_sub", "axion", "cdm", "cdm_HR", "axion_HR"])
    dc_mod = _load_data_module("DC")

    ds = dc_mod.LensingDataset(str(tmp_path), ["no_sub", "axion", "cdm"], num_samples=2)
    assert len(ds) == 6
    assert [ds[i][1] for i in range(len(ds))] == [0, 0, 1, 1, 2, 2]

    ds_hr = dc_mod.LensingDataset(f"{tmp_path}/", ["cdm_HR", "axion_HR"], num_samples=2)
    assert [ds_hr[i][1] for i in range(len(ds_hr))] == [2, 2, 1, 1]


@pytest.mark.parametrize("subpackage", SUBPACKAGES)
def test_all_datasets_handle_constant_images_without_nan_and_accept_dir_without_slash(
    tmp_path, subpackage
):
    _populate_synthetic_dataset(tmp_path, ["no_sub", "axion"])
    mod = _load_data_module(subpackage)

    for dir_arg in (str(tmp_path), f"{tmp_path}/"):
        ds = mod.LensingDataset(dir_arg, ["no_sub", "axion"], num_samples=2)
        item0 = ds[0]
        item1 = ds[1]
        img0 = item0[0] if isinstance(item0, tuple) else item0
        img1 = item1[0] if isinstance(item1, tuple) else item1

        assert torch.isfinite(img0).all()
        assert torch.equal(img0, torch.zeros_like(img0))
        assert torch.isfinite(img1).all()
        assert torch.isclose(img1.min(), torch.tensor(0.0, dtype=img1.dtype))
        assert torch.isclose(img1.max(), torch.tensor(1.0, dtype=img1.dtype))


def test_gan_lensing_dataset4_handles_constant_images_and_dir_without_slash(tmp_path):
    _populate_synthetic_dataset(tmp_path, ["no_sub"])
    gan_mod = _load_data_module("GAN")

    ds4 = gan_mod.LensingDataset4(str(tmp_path), ["no_sub"], num_samples=2)
    img0 = ds4[0]
    img1 = ds4[1]

    assert torch.isfinite(img0).all()
    assert torch.equal(img0, torch.zeros_like(img0))
    assert torch.isclose(img1.min(), torch.tensor(0.0, dtype=img1.dtype))
    assert torch.isclose(img1.max(), torch.tensor(1.0, dtype=img1.dtype))


@pytest.mark.parametrize("subpackage", ("fGAN", "GAN", "RCAN", "sparse", "vanilla"))
def test_datasets_preserve_raw_deflection_angles_for_aux_alpha(tmp_path, subpackage):
    _populate_synthetic_dataset(tmp_path, ["axion"], aux="_alpha_")
    mod = _load_data_module(subpackage)

    ds = mod.LensingDataset(str(tmp_path), ["axion"], num_samples=2, aux="_alpha_")
    alpha = ds[1]
    assert torch.isclose(alpha.min(), torch.tensor(-2.0, dtype=alpha.dtype))
    assert torch.isclose(alpha.max(), torch.tensor(6.0, dtype=alpha.dtype))


@pytest.mark.parametrize("subpackage", SUBPACKAGES)
def test_datasets_validate_invalid_inputs_and_index_bounds(tmp_path, subpackage):
    _populate_synthetic_dataset(tmp_path, ["no_sub"])
    mod = _load_data_module(subpackage)

    with pytest.raises(ValueError):
        mod.LensingDataset(str(tmp_path), [], num_samples=2)
    with pytest.raises(ValueError):
        mod.LensingDataset(str(tmp_path), ["no_sub"], num_samples=0)
    with pytest.raises(ValueError):
        mod.LensingDataset(str(tmp_path), ["no_sub"], num_samples=-1)

    ds = mod.LensingDataset(str(tmp_path), ["no_sub"], num_samples=2)
    with pytest.raises(IndexError):
        _ = ds[-1]
    with pytest.raises(IndexError):
        _ = ds[2]


def test_dc_dataset_rejects_unknown_class_names(tmp_path):
    dc_mod = _load_data_module("DC")
    with pytest.raises(ValueError):
        dc_mod.LensingDataset(str(tmp_path), ["unknown_class"], num_samples=1)


def test_dataloader_batching_with_synthetic_datasets(tmp_path):
    _populate_synthetic_dataset(tmp_path, ["no_sub", "axion", "cdm"])
    dc_mod = _load_data_module("DC")
    rcan_mod = _load_data_module("RCAN")

    dc_loader = DataLoader(
        dc_mod.LensingDataset(str(tmp_path), ["no_sub", "axion", "cdm"], num_samples=2),
        batch_size=2,
        shuffle=False,
    )
    batches = list(dc_loader)
    assert len(batches) == 3
    assert batches[0][0].shape == (2, 1, 8, 8)
    assert batches[1][1].tolist() == [1, 1]
    assert batches[2][1].tolist() == [2, 2]
    assert all(torch.isfinite(imgs).all() for imgs, _ in batches)

    rcan_loader = DataLoader(
        rcan_mod.LensingDataset(str(tmp_path), ["no_sub", "axion"], num_samples=2),
        batch_size=2,
        shuffle=False,
    )
    rcan_batches = list(rcan_loader)
    assert len(rcan_batches) == 2
    assert rcan_batches[0].shape == (2, 1, 8, 8)
    assert all(torch.isfinite(imgs).all() for imgs in rcan_batches)
