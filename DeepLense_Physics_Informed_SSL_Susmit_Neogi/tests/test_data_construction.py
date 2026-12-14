"""Reproducibility checks for data_preparation/data_construction.py.

Run from the project directory:  python -m pytest tests -q -rs
(``-rs`` lists skipped tests; these tests are skipped when lenstronomy is not installed.)

Comparisons are between runs in the same environment (same NumPy / lenstronomy
versions). They do not claim bit-for-bit equality across versions or platforms.
"""
import csv
import inspect

import numpy as np
import pytest

pytest.importorskip("lenstronomy")
from data_preparation import data_construction as dc
from data_preparation.data_construction import generate

N_SAMPLES = 3


def _run(tmp_path, name, seed, n=N_SAMPLES):
    out = tmp_path / name
    generate(n, out, seed=seed, show_progress=False)
    image_paths = sorted((out / "images").glob("*.npy"))
    with open(out / "labels.csv", newline="") as f:
        labels = list(csv.DictReader(f))
    # One image per CSV row, and every row points to an existing image.
    assert len(image_paths) == n
    assert len(labels) == n
    assert sorted(row["filename"] for row in labels) == [p.name for p in image_paths]
    images = [np.load(out / "images" / row["filename"]) for row in labels]
    for img in images:
        assert img.shape == (dc.IMAGE_SIZE, dc.IMAGE_SIZE) and img.dtype == np.float32
        assert np.isfinite(img).all()
    return images, labels


def _fixed_simulation_inputs():
    data, psf = dc.make_data_and_psf()
    params = dc.build_kwargs(1.2, np.random.default_rng(123))
    return (data, psf) + params  # data, psf, lens_model, light_model, lens_kw, src_kw, lml, llm


def test_same_seed_gives_identical_images_and_labels(tmp_path):
    images_a, labels_a = _run(tmp_path, "a", seed=42)
    images_b, labels_b = _run(tmp_path, "b", seed=42)
    assert labels_a == labels_b
    for a, b in zip(images_a, images_b):
        np.testing.assert_array_equal(a, b)


def test_different_seeds_give_different_images(tmp_path):
    images_a, _ = _run(tmp_path, "a", seed=1)
    images_b, _ = _run(tmp_path, "b", seed=2)
    assert not np.array_equal(images_a[0], images_b[0])


def test_seed_zero_is_reproducible_and_differs_from_seed_one(tmp_path):
    images_a, labels_a = _run(tmp_path, "a", seed=0)
    images_b, labels_b = _run(tmp_path, "b", seed=0)
    images_c, labels_c = _run(tmp_path, "c", seed=1)
    assert labels_a == labels_b
    for a, b in zip(images_a, images_b):
        np.testing.assert_array_equal(a, b)
    assert labels_a != labels_c
    assert not np.array_equal(images_a[0], images_c[0])


def test_unseeded_runs_remain_stochastic(tmp_path):
    images_a, labels_a = _run(tmp_path, "a", seed=None)
    images_b, labels_b = _run(tmp_path, "b", seed=None)
    assert labels_a != labels_b
    assert not np.array_equal(images_a[0], images_b[0])


def test_fixed_parameters_same_noise_seed_gives_identical_image():
    args = _fixed_simulation_inputs()
    a = dc.simulate_one(*args, rng_noise=np.random.default_rng(5))
    b = dc.simulate_one(*args, rng_noise=np.random.default_rng(5))
    np.testing.assert_array_equal(a, b)


def test_fixed_parameters_different_noise_seeds_give_different_noise():
    args = _fixed_simulation_inputs()
    a = dc.simulate_one(*args, rng_noise=np.random.default_rng(5))
    b = dc.simulate_one(*args, rng_noise=np.random.default_rng(6))
    assert not np.array_equal(a, b)


def test_simulate_one_without_rng_noise_is_still_stochastic():
    args = _fixed_simulation_inputs()
    a = dc.simulate_one(*args)
    b = dc.simulate_one(*args)
    assert a.shape == (dc.IMAGE_SIZE, dc.IMAGE_SIZE) and a.dtype == np.float32
    assert not np.array_equal(a, b)


def test_simulate_one_signature_is_backward_compatible():
    params = list(inspect.signature(dc.simulate_one).parameters.values())
    assert [p.name for p in params[:8]] == [
        "data", "psf", "lens_model", "light_model", "lens_kwargs",
        "source_kwargs", "lens_model_list", "light_model_list"]
    assert params[8].name == "rng_noise" and params[8].default is None
    assert len(params) == 9


def test_labels_match_the_original_parameter_sampling_sequence(tmp_path):
    """The CSV must hold exactly what default_rng(seed) yields through build_kwargs,
    i.e. the parameter stream is not shared with, or shifted by, the noise stream."""
    _, labels = _run(tmp_path, "a", seed=42)
    rng = np.random.default_rng(42)
    for row in labels:
        theta_E = float(rng.uniform(*dc.EINSTEIN_RADIUS_RANGE))
        _, _, lens_kw, src_kw, _, _ = dc.build_kwargs(theta_E, rng)
        assert float(row["einstein_radius"]) == theta_E
        assert float(row["lens_e1"]) == lens_kw[0]["e1"]
        assert float(row["lens_cy"]) == lens_kw[0]["center_y"]
        assert float(row["src_amp"]) == src_kw[0]["amp"]
        assert float(row["src_cy"]) == src_kw[0]["center_y"]


def test_noise_disabled_does_not_change_parameters_or_scientific_image(tmp_path, monkeypatch):
    _, labels_noisy = _run(tmp_path, "noisy", seed=7)
    monkeypatch.setattr(dc, "BACKGROUND_NOISE", "NONE")
    images_a, labels_a = _run(tmp_path, "clean_a", seed=7)
    images_b, labels_b = _run(tmp_path, "clean_b", seed=7)
    assert labels_a == labels_noisy == labels_b          # parameter sampling untouched
    for a, b in zip(images_a, images_b):
        np.testing.assert_array_equal(a, b)               # no noise left
    # The same noiseless image is what the noisy image is built on: removing noise
    # leaves a signal that the noisy image scatters around (loose, non-flaky bound).
    monkeypatch.undo()
    noisy, _ = _run(tmp_path, "noisy2", seed=7)
    assert not np.array_equal(noisy[0], images_a[0])
    assert abs(float(np.mean(noisy[0] - images_a[0]))) < 0.05 * float(np.max(images_a[0]))
