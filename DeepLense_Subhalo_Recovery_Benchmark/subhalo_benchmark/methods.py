"""
Methods under test.

A method maps a batch of noisy observations to the images the detector looks
at. Every method gets the same low-resolution observations. The high-resolution
reference instead gets an independent high-resolution observation of the same
lens, which gives the ceiling the super-resolution methods are aiming for.

To add a method (e.g. a diffusion model), subclass ``Method`` and implement
``__call__``. It receives arrays of shape (n, 64, 64) and (n, 128, 128) and
returns an array of shape (n, H, W). Outputs may use any scale, because the
detector calibrates each method separately.
"""

import importlib.util
import json
import os

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PHYSICS_SR_DIR = os.path.join(REPO_ROOT, "DeepLense_Physics_Informed_Super_Resolution_Anirudh_Shankar")


class Method:
    name = "method"

    def __call__(self, lr, hr):
        raise NotImplementedError


class NativeLR(Method):
    """The low-resolution observation itself: the floor any SR method should beat."""

    name = "native_lr"

    def __call__(self, lr, hr):
        return np.asarray(lr, dtype=float)


class HighResTruth(Method):
    """An independent high-resolution observation: the ceiling."""

    name = "hr_truth"

    def __call__(self, lr, hr):
        return np.asarray(hr, dtype=float)


class Bicubic(Method):
    """Bicubic upscaling, numerically matching PyTorch's ``interpolate(mode="bicubic")``."""

    name = "bicubic"

    def __init__(self, factor=2):
        self.factor = factor

    def __call__(self, lr, hr):
        return bicubic_upscale(np.asarray(lr, dtype=float), self.factor)


def _keys_kernel(t, a=-0.75):
    t = np.abs(t)
    return np.where(
        t <= 1,
        (a + 2) * t**3 - (a + 3) * t**2 + 1,
        np.where(t < 2, a * t**3 - 5 * a * t**2 + 8 * a * t - 4 * a, 0.0),
    )


def _upscale_axis(images, factor, axis):
    n_in = images.shape[axis]
    n_out = n_in * factor
    # align_corners=False: output pixel centres mapped back to input coordinates.
    src = (np.arange(n_out) + 0.5) / factor - 0.5
    base = np.floor(src).astype(int)
    frac = src - base
    out = 0
    for offset in (-1, 0, 1, 2):
        idx = np.clip(base + offset, 0, n_in - 1)
        weight = _keys_kernel(frac - offset)
        shape = [1] * images.ndim
        shape[axis] = n_out
        out = out + np.take(images, idx, axis=axis) * weight.reshape(shape)
    return out


def bicubic_upscale(images, factor=2):
    """
    :param images: Array of shape (n, H, W) or (H, W)
    :return: Array upscaled by ``factor`` along both spatial axes
    """
    images = np.asarray(images, dtype=float)
    return _upscale_axis(_upscale_axis(images, factor, axis=-2), factor, axis=-1)


class PhysicsInformedFGAN(Method):
    """
    The physics-informed fGAN from Anirudh Shankar's GSoC 2024 project.

    The network predicts a deflection field from the (min-max normalised)
    low-resolution image. A Sersic source is then re-lensed through that field
    at twice the resolution. This adapter repeats the inference steps of
    ``fGAN/Evaluation.ipynb`` in batch form.

    Requires ``torch``. Uses ``fGAN/Weights_<model_number>.pt``; model 2 is
    the Euclid configuration that ``simulate.PairedLensSimulator`` reproduces.
    """

    name = "fgan"

    def __init__(self, model_number=2, project_dir=PHYSICS_SR_DIR, device=None, batch_size=64):
        import torch

        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.batch_size = batch_size

        with open(os.path.join(project_dir, "config.json")) as f:
            config = json.load(f)
        resolution_key = {1: "resolution", 2: "resolution_2", 3: "resolution_3"}[model_number]
        self.resolution = config[resolution_key]
        self.magnification = config["magnification"]
        if config["n_magnification"] != 1:
            raise NotImplementedError("Only single-step magnification is supported.")

        models = _load_module(os.path.join(project_dir, "fGAN", "models.py"), "deeplense_fgan_models")
        self.alpha_model = models.SISR(
            magnification=self.magnification,
            n_mag=config["n_magnification"],
            residual_depth=config["alpha_depth"],
            in_channels=1,
            latent_channel_count=config["latent_channels"],
        ).to(self.device)
        weights = os.path.join(project_dir, "fGAN", f"Weights_{model_number}.pt")
        self.alpha_model.load_state_dict(torch.load(weights, map_location=self.device, weights_only=True))
        self.alpha_model.eval()
        self.lens = models.SersicProfiler(
            resolution=self.resolution, device=self.device, discriminators=None,
            feature_extractor=None, sersic_args=[1, 1, 0.25],
        )

        # alpha_scaling from Evaluation.ipynb: maps the sigmoid output to
        # radial deflection in [alpha_l, alpha_h] and a small tangential term.
        span = config["alpha_h"] - config["alpha_l"]
        t_span = span * config["alpha_t_scaling"]
        self._alpha_coeff = torch.tensor([span, t_span], device=self.device).view(1, 2, 1, 1)
        self._alpha_disp = torch.tensor([config["alpha_l"], -t_span / 2], device=self.device).view(1, 2, 1, 1)

    def __call__(self, lr, hr):
        lr = np.asarray(lr, dtype=float)
        outputs = [self._run(lr[i:i + self.batch_size]) for i in range(0, len(lr), self.batch_size)]
        return np.concatenate(outputs, axis=0)

    def _run(self, lr):
        torch = self.torch
        with torch.no_grad():
            x = torch.tensor(lr, dtype=torch.float32, device=self.device)[:, None]
            # Per-image min-max normalisation, as in fGAN/data.py.
            lo = x.amin(dim=(2, 3), keepdim=True)
            hi = x.amax(dim=(2, 3), keepdim=True)
            x = (x - lo) / (hi - lo)
            alpha = self.alpha_model(x) * self._alpha_coeff + self._alpha_disp
            # Same call order as SersicProfiler.get_sample.
            alpha_lr = torch.nn.functional.interpolate(alpha, scale_factor=1 / self.magnification, mode="bicubic")
            _, _, _, image = self.lens.create_lensing(
                x, alpha_lr, alpha, self.resolution, self.resolution / self.magnification, self.magnification
            )
        return image[:, 0].cpu().numpy().astype(float)


def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


AVAILABLE_METHODS = {
    NativeLR.name: NativeLR,
    Bicubic.name: Bicubic,
    PhysicsInformedFGAN.name: PhysicsInformedFGAN,
    HighResTruth.name: HighResTruth,
}


def build_methods(names):
    return [AVAILABLE_METHODS[name]() for name in names]
