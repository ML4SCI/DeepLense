"""
Paired strong-lensing simulations for the subhalo injection-recovery benchmark.

Every image in a benchmark run shares one main lens and one source. The only
thing that changes between a "smooth" image and a "subhalo" image is a single
point-mass subhalo, so any difference a method reports can be traced back to
that subhalo (or to noise, which the detector calibrates for).

The physical setup mirrors ``DeepLense_Physics_Informed_Super_Resolution_
Anirudh_Shankar/Simulations`` (model 2: Euclid VIS, SIS main halo of 1e12
solar masses at z=0.5, Sersic source at z=1.0, 64x64 low-resolution and
128x128 high-resolution cut-outs), so the pretrained fGAN weights in that
project see images from the distribution they were trained on.

Noiseless images are rendered once per configuration with lenstronomy. Noise
is added separately with explicit seeds, which makes thousands of noise
realisations cheap and exactly reproducible.
"""

from dataclasses import dataclass, field, asdict

import numpy as np

# Constants used by DeepLense's ``mass_to_radius`` (SI units).
_G = 6.67430e-11
_C = 2.99792458e8
_M_SUN = 1.98840987e30
_RAD_TO_ARCSEC = 206265.0


def einstein_radius_arcsec(mass, z_lens=0.5, z_source=1.0, H0=70.0, Om0=0.3, Ob0=0.05):
    """
    Point-mass Einstein radius, using the same convention as
    ``DeepLens.mass_to_radius`` in the existing DeepLense simulations.

    That convention uses luminosity distances and D_LS = D_S - D_L. It is kept
    on purpose so that the main halo matches what the pretrained models were
    trained on; it is not the textbook angular-diameter-distance formula.

    :param mass: Mass in solar masses (scalar or array)
    :return: Einstein radius in arcseconds
    """
    from astropy.cosmology import FlatLambdaCDM
    from astropy import units as u

    if z_source <= z_lens:
        raise ValueError("The source must be at a higher redshift than the lens.")
    cosmo = FlatLambdaCDM(H0=H0, Om0=Om0, Ob0=Ob0)
    d_l = cosmo.luminosity_distance(z_lens).to(u.m).value
    d_s = cosmo.luminosity_distance(z_source).to(u.m).value
    d_ls = d_s - d_l
    mass_kg = np.asarray(mass, dtype=float) * _M_SUN
    theta = np.sqrt(4 * _G * mass_kg / _C**2 * d_ls / (d_l * d_s))
    return theta * _RAD_TO_ARCSEC


@dataclass
class LensConfig:
    """Fixed lens and source for one benchmark run."""

    main_halo_mass: float = 1e12
    z_lens: float = 0.5
    z_source: float = 1.0
    source_magnitude: float = 20.0
    source_R_sersic: float = 0.25
    source_n_sersic: float = 1.0
    source_e1: float = -0.1
    source_e2: float = 0.1
    # The existing simulations draw the source centre uniformly in [-0.35, 0.35].
    # Here it is fixed so that the smooth and subhalo images share one source.
    source_center_x: float = 0.1
    source_center_y: float = -0.05
    lr_numpix: int = 64
    hr_factor: int = 2
    euclid_coadd_years: int = 6

    def to_dict(self):
        return asdict(self)


@dataclass
class Subhalo:
    """A single point-mass subhalo, placed in the lens plane (arcsec)."""

    mass: float
    x: float
    y: float


@dataclass
class RenderedImages:
    """Noiseless images of one configuration at both resolutions."""

    lr: np.ndarray
    hr: np.ndarray
    subhalo: Subhalo = None
    meta: dict = field(default_factory=dict)


class PairedLensSimulator:
    """
    Renders noiseless smooth and subhalo images of one fixed lens system, and
    adds seeded noise to them.

    Requires ``lenstronomy`` and ``astropy``.
    """

    def __init__(self, config=None):
        from lenstronomy.SimulationAPI.ObservationConfig.Euclid import Euclid

        self.config = config or LensConfig()
        c = self.config
        band = Euclid(band="VIS", psf_type="GAUSSIAN", coadd_years=c.euclid_coadd_years)
        self._band_lr = band.kwargs_single_band()
        self._band_hr = dict(self._band_lr)
        self._band_hr["pixel_scale"] = self._band_lr["pixel_scale"] / c.hr_factor

        self.lr_pixel_scale = self._band_lr["pixel_scale"]
        self.hr_pixel_scale = self._band_hr["pixel_scale"]
        self.hr_numpix = c.lr_numpix * c.hr_factor
        self.main_theta_E = float(einstein_radius_arcsec(c.main_halo_mass, c.z_lens, c.z_source))

        self._sim_lr = self._make_sim(self._band_lr, c.lr_numpix)
        self._sim_hr = self._make_sim(self._band_hr, self.hr_numpix)

    @property
    def field_of_view(self):
        """Half-width of the cut-out, in arcsec."""
        return self.lr_pixel_scale * self.config.lr_numpix / 2

    def _make_sim(self, band, numpix):
        from lenstronomy.SimulationAPI.sim_api import SimAPI

        kwargs_model = {
            "lens_model_list": ["SIS", "POINT_MASS"],
            "source_light_model_list": ["SERSIC_ELLIPSE"],
        }
        try:
            return SimAPI(num_pix=numpix, kwargs_single_band=band, kwargs_model=kwargs_model)
        except TypeError:  # lenstronomy < 1.12 spells it ``numpix``
            return SimAPI(numpix=numpix, kwargs_single_band=band, kwargs_model=kwargs_model)

    def _kwargs(self, subhalo):
        c = self.config
        kwargs_lens = [{"theta_E": self.main_theta_E, "center_x": 0.0, "center_y": 0.0}]
        if subhalo is None:
            # A zero-mass point mass keeps the model list identical for both images.
            kwargs_lens.append({"theta_E": 0.0, "center_x": 0.0, "center_y": 0.0})
        else:
            theta_sub = float(einstein_radius_arcsec(subhalo.mass, c.z_lens, c.z_source))
            kwargs_lens.append({"theta_E": theta_sub, "center_x": subhalo.x, "center_y": subhalo.y})
        kwargs_source_mag = [{
            "magnitude": c.source_magnitude, "R_sersic": c.source_R_sersic,
            "n_sersic": c.source_n_sersic, "e1": c.source_e1, "e2": c.source_e2,
            "center_x": c.source_center_x, "center_y": c.source_center_y,
        }]
        return kwargs_lens, kwargs_source_mag

    def _render(self, sim, subhalo):
        kwargs_lens, kwargs_source_mag = self._kwargs(subhalo)
        _, kwargs_source, _ = sim.magnitude2amplitude(None, kwargs_source_mag, None)
        image_model = sim.image_model_class({"point_source_supersampling_factor": 1})
        return np.asarray(image_model.image(kwargs_lens, kwargs_source, None, None), dtype=float)

    def render(self, subhalo=None):
        """
        Noiseless images of the lens, with or without a subhalo.

        :param subhalo: A ``Subhalo``, or ``None`` for the smooth lens
        :return: ``RenderedImages``
        """
        return RenderedImages(
            lr=self._render(self._sim_lr, subhalo),
            hr=self._render(self._sim_hr, subhalo),
            subhalo=subhalo,
        )

    def noise_params(self, resolution="lr"):
        """Exposure time and background RMS used when adding noise."""
        sim = self._sim_lr if resolution == "lr" else self._sim_hr
        return {"exposure_time": float(sim.exposure_time), "background_rms": float(sim.background_noise)}

    def add_noise(self, image, seed, resolution="lr"):
        """See ``add_noise``; uses this instrument's noise parameters."""
        return add_noise(image, seed=seed, **self.noise_params(resolution))


def add_noise(image, seed, exposure_time, background_rms):
    """
    Poisson source noise plus Gaussian background, as in lenstronomy's
    ``SimAPI.noise_for_model``, but driven by an explicit seed.

    :param image: Noiseless image in counts per second
    :param seed: Integer seed, so each realisation can be regenerated exactly
    :return: Noisy image
    """
    rng = np.random.default_rng(seed)
    counts = np.clip(image, 0, None) * exposure_time
    poisson = rng.poisson(counts) / exposure_time - np.clip(image, 0, None)
    background = rng.normal(0.0, background_rms, size=image.shape)
    return image + poisson + background
