"""Paired lens simulations: one fixed macro lens + source, with and without one NFW subhalo.

Forward model (per observation):
    sky (supersampled) --lens--> HR pixel grid --PSF_obs--> block-average by `factor` --> LR (+ Gaussian noise)

The macro lens, source and PSF are fixed across the whole benchmark; only the subhalo
mass / position and the noise realisation change. That isolates "can this pipeline see the
subhalo" from "can it model a different lens".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from lenstronomy.Cosmo.lens_cosmo import LensCosmo
from lenstronomy.Data.imaging_data import ImageData
from lenstronomy.Data.psf import PSF
from lenstronomy.ImSim.image_model import ImageModel
from lenstronomy.LensModel.lens_model import LensModel
from lenstronomy.LightModel.light_model import LightModel


@dataclass
class SceneConfig:
    # Geometry
    n_hr: int = 128               # HR pixels per side
    pix_hr: float = 0.04          # arcsec / HR pixel
    factor: int = 2               # LR pixel = factor x HR pixel
    psf_fwhm: float = 0.10        # arcsec, PSF of the (LR) observation
    supersampling: int = 3
    # Cosmology / redshifts
    z_lens: float = 0.5
    z_source: float = 1.0
    # Macro lens (SIE + external shear) and source (Sersic); arcsec units
    kwargs_sie: dict = field(default_factory=lambda: dict(
        theta_E=1.2, e1=0.10, e2=-0.05, center_x=0.0, center_y=0.0))
    kwargs_shear: dict = field(default_factory=lambda: dict(gamma1=0.03, gamma2=-0.01, ra_0=0.0, dec_0=0.0))
    kwargs_source: dict = field(default_factory=lambda: dict(
        amp=20.0, R_sersic=0.15, n_sersic=1.5, e1=0.05, e2=0.0, center_x=0.05, center_y=0.02))
    # Subhalo
    subhalo_concentration: float = 15.0
    # Noise: Gaussian, sigma set so that peak(LR noiseless smooth image) / sigma = peak_snr
    peak_snr: float = 30.0

    @property
    def n_lr(self) -> int:
        if self.n_hr % self.factor:
            raise ValueError("n_hr must be divisible by factor")
        return self.n_hr // self.factor

    @property
    def pix_lr(self) -> float:
        return self.pix_hr * self.factor


class LensScene:
    """Renders noiseless HR/LR images of the fixed lens with an optional subhalo."""

    def __init__(self, cfg: SceneConfig | None = None):
        self.cfg = cfg = cfg or SceneConfig()
        self.lens_cosmo = LensCosmo(cfg.z_lens, cfg.z_source)
        half = (cfg.n_hr - 1) / 2.0 * cfg.pix_hr
        data = ImageData(
            image_data=np.zeros((cfg.n_hr, cfg.n_hr)),
            ra_at_xy_0=-half, dec_at_xy_0=-half,
            transform_pix2angle=np.eye(2) * cfg.pix_hr,
        )
        psf = PSF(psf_type="GAUSSIAN", fwhm=cfg.psf_fwhm)
        numerics = dict(supersampling_factor=cfg.supersampling)
        source = LightModel(["SERSIC_ELLIPSE"])
        self._img_smooth = ImageModel(data, psf, LensModel(["SIE", "SHEAR"]), source, kwargs_numerics=numerics)
        self._img_sub = ImageModel(data, psf, LensModel(["SIE", "SHEAR", "NFW"]), source, kwargs_numerics=numerics)
        self._kw_macro = [dict(cfg.kwargs_sie), dict(cfg.kwargs_shear)]
        self._kw_src = [dict(cfg.kwargs_source)]

        # HR pixel-centre coordinates (arcsec), x = RA-like axis along columns
        coords = (np.arange(cfg.n_hr) - (cfg.n_hr - 1) / 2.0) * cfg.pix_hr
        self.x_hr, self.y_hr = np.meshgrid(coords, coords)
        lr_coords = (np.arange(cfg.n_lr) - (cfg.n_lr - 1) / 2.0) * cfg.pix_lr
        self.x_lr, self.y_lr = np.meshgrid(lr_coords, lr_coords)

        self.hr_smooth = self.render_hr()
        self.lr_smooth = self.downsample(self.hr_smooth)
        self.sigma_lr = float(self.lr_smooth.max() / cfg.peak_snr)

    # ------------------------------------------------------------------ rendering
    def subhalo_kwargs(self, mass: float, x: float, y: float) -> dict:
        """NFW with M200 = mass [M_sun] at (x, y) arcsec, lens-plane redshift."""
        rs, alpha_rs = self.lens_cosmo.nfw_physical2angle(mass, self.cfg.subhalo_concentration)
        return dict(Rs=float(rs), alpha_Rs=float(alpha_rs), center_x=float(x), center_y=float(y))

    def render_hr(self, subhalo: tuple[float, float, float] | None = None) -> np.ndarray:
        """Noiseless PSF-convolved image on the HR grid. subhalo = (mass, x, y) or None."""
        if subhalo is None:
            return np.asarray(self._img_smooth.image(self._kw_macro, self._kw_src))
        kw = self._kw_macro + [self.subhalo_kwargs(*subhalo)]
        return np.asarray(self._img_sub.image(kw, self._kw_src))

    def downsample(self, hr: np.ndarray) -> np.ndarray:
        """Block-average HR -> LR (flux per pixel convention preserved as surface brightness)."""
        f = self.cfg.factor
        n = hr.shape[-1] // f
        return hr.reshape(*hr.shape[:-2], n, f, n, f).mean(axis=(-1, -3))

    def render_lr(self, subhalo=None) -> np.ndarray:
        return self.downsample(self.render_hr(subhalo))

    # ------------------------------------------------------------------ noise
    def observe(self, hr_clean: np.ndarray, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """n noisy exposures of one noiseless HR image, returned on both grids.

        Noise is drawn on HR pixels with sigma_lr * factor, so block-averaging it gives LR noise
        with exactly sigma_lr. The LR and HR observations are therefore the *same* exposure
        (same photons), which makes the HR oracle a fair upper bound and lets every method be
        evaluated on identical noise realisations (paired comparison, lower variance).
        """
        noise_hr = rng.normal(0.0, self.sigma_lr * self.cfg.factor, size=(n, *hr_clean.shape))
        hr = hr_clean[None] + noise_hr
        return self.downsample(hr), hr

    def arc_mask_hr(self, frac: float = 0.05, dilate_arcsec: float = 0.2) -> np.ndarray:
        """Pixels carrying lensed light (where a subhalo can leave a signature), dilated."""
        from scipy.ndimage import binary_dilation

        m = self.hr_smooth > frac * self.hr_smooth.max()
        r = max(1, int(round(dilate_arcsec / self.cfg.pix_hr)))
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        return binary_dilation(m, structure=(xx**2 + yy**2) <= r * r)
