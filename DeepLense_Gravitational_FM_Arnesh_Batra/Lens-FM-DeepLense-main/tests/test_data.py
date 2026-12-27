import numpy as np
import pytest

from lens_lejepa.data import (
    AxionMassDataset,
    LensClassificationDataset,
    SyntheticSuperResolutionDataset,
    UnlabelledLensDataset,
    few_shot_split,
    quantile_split,
    quantile_subsample,
    stratified_split,
)
from lens_lejepa.data.io import load_axion_image_and_log_mass, load_lens_image


def test_loader_handles_every_storage_format(tmp_path):
    image = np.random.rand(20, 20).astype(np.float32)
    np.save(tmp_path / "plain.npy", image)
    np.save(tmp_path / "channel.npy", image[None])
    wrapped = np.empty(2, dtype=object)
    wrapped[0], wrapped[1] = image, 1e-23
    np.save(tmp_path / "axion.npy", wrapped, allow_pickle=True)
    for name in ("plain", "channel", "axion"):
        assert load_lens_image(tmp_path / f"{name}.npy").shape == (1, 20, 20)


def test_datasets(fake_root):
    cls = LensClassificationDataset(fake_root, image_size=32)
    item = cls[0]
    assert item["image"].shape == (1, 32, 32)
    assert abs(float(item["image"].mean())) < 1e-4  # standardised
    assert sorted(set(cls.labels.tolist())) == [0, 1, 2]

    reg = AxionMassDataset(fake_root, image_size=32)
    assert len(reg) == 12 and np.all((reg.targets >= -24) & (reg.targets <= -22))

    sr = SyntheticSuperResolutionDataset(fake_root, image_size=32)
    pair = sr[0]
    assert pair["high_res"].shape == (1, 64, 64) and pair["low_res"].shape == (1, 32, 32)
    assert pair["high_res"].min() >= 0 and pair["high_res"].max() <= 1

    ssl = UnlabelledLensDataset(fake_root, image_size=32, max_samples=10)
    assert len(ssl) == 10 and set(ssl[0]) == {"image"}


def test_stratified_split_is_disjoint_and_deterministic():
    labels = np.repeat([0, 1, 2], 100)
    train, val = stratified_split(labels, 0.8, seed=42)
    assert not set(train) & set(val) and len(train) + len(val) == 300
    assert np.bincount(labels[train]).tolist() == [80, 80, 80]
    assert np.array_equal(train, stratified_split(labels, 0.8, seed=42)[0])


def test_few_shot_split():
    labels = np.repeat([0, 1, 2], 100)
    train, val = few_shot_split(labels, shots_per_class=20, val_fraction=0.25, seed=0)
    assert np.bincount(labels[train]).tolist() == [20, 20, 20]
    assert np.bincount(labels[val]).tolist() == [5, 5, 5]
    assert not set(train) & set(val)


def test_quantile_split_covers_range():
    values = np.random.RandomState(0).uniform(-24, -22, 1000)
    train, val = quantile_split(values, 0.8, seed=0)
    assert not set(train) & set(val) and len(train) + len(val) == 1000
    assert values[val].min() < -23.7 and values[val].max() > -22.3
    subset = quantile_subsample(values, 100, seed=0)
    assert len(subset) == len(set(subset)) == 100


def test_shift_image_and_training_jitter(fake_root):
    from lens_lejepa.data.io import shift_image

    image = np.arange(16, dtype=np.float32).reshape(1, 4, 4)
    shifted = shift_image(image, 1, -1)
    assert shifted[0, 1, 0] == image[0, 0, 1] and shifted[0, 0, 0] == image.min()
    jittered = LensClassificationDataset(fake_root, 32, jitter=2)
    assert jittered[0]["image"].shape == (1, 32, 32)


def _save_axion(path, image_payload, mass=1e-23):
    wrapped = np.empty(2, dtype=object)
    wrapped[0], wrapped[1] = image_payload, mass
    np.save(path, wrapped, allow_pickle=True)


def test_load_axion_image_and_log_mass_normalizes_layouts_and_nested_objects(tmp_path):
    base_1c = np.arange(20 * 20, dtype=np.float32).reshape(20, 20)
    base_3c = np.arange(20 * 20 * 3, dtype=np.float32).reshape(3, 20, 20)

    _save_axion(tmp_path / "hw.npy", base_1c)
    _save_axion(tmp_path / "chw1.npy", base_1c[None])
    _save_axion(tmp_path / "hwc1.npy", base_1c[:, :, None])
    _save_axion(tmp_path / "chw3.npy", base_3c)
    _save_axion(tmp_path / "hwc3.npy", np.moveaxis(base_3c, 0, -1))

    nested_inner = np.empty(1, dtype=object)
    nested_inner[0] = np.moveaxis(base_3c, 0, -1)
    _save_axion(tmp_path / "nested_hwc3.npy", nested_inner)

    for name in ("hw", "chw1", "hwc1"):
        img, log_mass = load_axion_image_and_log_mass(tmp_path / f"{name}.npy")
        assert img.shape == (1, 20, 20)
        assert img.dtype == np.float32
        assert np.array_equal(img, base_1c[None])
        assert np.isclose(log_mass, -23.0)

    for name in ("chw3", "hwc3", "nested_hwc3"):
        img, log_mass = load_axion_image_and_log_mass(tmp_path / f"{name}.npy")
        assert img.shape == (3, 20, 20)
        assert img.dtype == np.float32
        assert np.array_equal(img, base_3c)
        assert np.isclose(log_mass, -23.0)

    _save_axion(tmp_path / "bad_shape.npy", np.zeros((20, 20, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="Unsupported image shape"):
        load_axion_image_and_log_mass(tmp_path / "bad_shape.npy")


def test_axion_mass_dataset_preserves_spatial_structure_for_channels_last(tmp_path):
    chw_dir = tmp_path / "chw" / "axion"
    hwc_dir = tmp_path / "hwc" / "axion"
    chw_dir.mkdir(parents=True)
    hwc_dir.mkdir(parents=True)

    # Asymmetric spatial pattern so averaging over H instead of C destroys top-vs-bottom contrast.
    chw = np.zeros((3, 32, 32), dtype=np.float32)
    chw[:, :8, :8] = 1.0
    hwc = np.moveaxis(chw, 0, -1)

    _save_axion(chw_dir / "sample.npy", chw, mass=1e-23)
    _save_axion(hwc_dir / "sample.npy", hwc, mass=1e-23)

    ds_chw = AxionMassDataset(chw_dir.parent, image_size=32, distortion=True)
    ds_hwc = AxionMassDataset(hwc_dir.parent, image_size=32, distortion=True)

    item_chw = ds_chw[0]
    item_hwc = ds_hwc[0]

    assert item_hwc["image"].shape == (1, 32, 32)
    assert item_hwc["distortion"].shape == (1, 32, 32)
    assert np.allclose(item_hwc["image"].numpy(), item_chw["image"].numpy())
    assert np.allclose(item_hwc["distortion"].numpy(), item_chw["distortion"].numpy())
