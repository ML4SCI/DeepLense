"""Detection statistics, null calibration at a fixed false-positive rate, and the sensitivity grid.

For every method M the procedure is:

1. Null reference  (n_null_ref smooth-lens exposures): mu0 = E[M(obs)], v0 = Var[M(obs)] per pixel.
   This is the "expected image if there is no subhalo" *as seen through M*, including whatever
   bias or texture M adds. Estimated empirically, so it is valid for nonlinear networks too.
2. Null threshold  (independent n_null_thr exposures): compute each statistic, take the
   (1 - fpr) quantile. Every method is thereby held to the same false-positive rate, which is
   the only fair way to compare a smooth interpolator with a network that may hallucinate.
3. Signal cells    (n_signal exposures per (mass, x, y)): TPR = fraction above threshold.

Statistics (r = M(obs) - mu0, z2 = r^2 / v0):
    chi2     blind, global : sum of z2 over the lensed-arc mask
    scan     blind, local  : max over the mask of Gaussian-smoothed (z2 - 1); also gives a location
                             -> "scan_loc" counts a detection only if the peak lies within
                                `loc_radius` of where the true perturbation peaks. Detections that
                                fire elsewhere are the spurious / mislocalised ones the issue asks about.
    matched  known position: <r, s / v0> / sqrt(<s, s / v0>), s = M(clean_sub) - M(clean_smooth).
                             Optimistic upper bound (you are told where to look).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

from .methods import Method
from .simulate import LensScene

STATS = ("chi2", "scan", "scan_loc", "matched")


@dataclass
class BenchConfig:
    masses: tuple = (1e8, 3e8, 1e9, 3e9, 1e10)
    grid_n: int = 9                 # positions per axis
    grid_half: float = 2.0          # arcsec, positions span [-grid_half, grid_half]
    n_signal: int = 64
    n_null_ref: int = 512
    n_null_thr: int = 1000
    fpr: float = 0.05
    scan_sigma: float = 0.08        # arcsec, smoothing of the scan statistic
    loc_radius: float = 0.25        # arcsec, localisation tolerance
    seed: int = 0


class _Grid:
    """Per-output-grid helpers (mask, coordinates, smoothing scale)."""

    def __init__(self, scene: LensScene, which: str, cfg: BenchConfig):
        if which == "hr":
            self.mask = scene.arc_mask_hr()
            self.x, self.y, pix = scene.x_hr, scene.y_hr, scene.cfg.pix_hr
        else:
            self.mask = scene.downsample(scene.arc_mask_hr().astype(float)) > 0
            self.x, self.y, pix = scene.x_lr, scene.y_lr, scene.cfg.pix_lr
        self.sig_pix = cfg.scan_sigma / pix
        self.xm, self.ym = self.x[self.mask], self.y[self.mask]

    def scan(self, z2: np.ndarray):
        """z2: (N,H,W) -> (max value, x, y) of smoothed (z2-1) inside the mask, per image."""
        sm = gaussian_filter(z2 - 1.0, sigma=(0, self.sig_pix, self.sig_pix), mode="constant")
        vals = sm[:, self.mask]
        idx = vals.argmax(axis=1)
        return vals[np.arange(len(vals)), idx], self.xm[idx], self.ym[idx]

    def peak_location(self, s: np.ndarray):
        sm = gaussian_filter(s**2, sigma=self.sig_pix, mode="constant")[self.mask]
        i = int(sm.argmax())
        return self.xm[i], self.ym[i]


def _obs_for(method: Method, lr, hr):
    return lr if method.input_grid == "lr" else hr


def run_benchmark(scene: LensScene, methods: list[Method], cfg: BenchConfig | None = None, progress=print):
    cfg = cfg or BenchConfig()
    masses = np.asarray(cfg.masses, float)
    pos = np.linspace(-cfg.grid_half, cfg.grid_half, cfg.grid_n)
    cells = [(im, iy, ix) for im in range(len(masses)) for iy in range(len(pos)) for ix in range(len(pos))]

    # Noiseless signal images, rendered once and shared by all methods.
    progress(f"rendering {len(cells)} subhalo images ...")
    clean_hr = {c: scene.render_hr((masses[c[0]], pos[c[2]], pos[c[1]])) for c in cells}

    results = dict(masses=masses, positions=pos, fpr=cfg.fpr, sigma_lr=scene.sigma_lr, methods={})
    for method in methods:
        progress(f"[{method.name}] null calibration")
        g = _Grid(scene, method.output_grid, cfg)
        m = g.mask
        # Same seed for every method -> identical noise realisations (paired comparison).
        rng = np.random.default_rng(cfg.seed)
        ref = method(_obs_for(method, *scene.observe(scene.hr_smooth, cfg.n_null_ref, rng)))
        mu0 = ref.mean(0)
        v0 = np.maximum(ref.var(0, ddof=1), 1e-12 * max(ref.var(), 1e-30))
        del ref

        r_null = (method(_obs_for(method, *scene.observe(scene.hr_smooth, cfg.n_null_thr, rng))) - mu0).astype(np.float32)
        z2_null = r_null**2 / v0
        q = 1.0 - cfg.fpr
        thr = dict(chi2=np.quantile(z2_null[:, m].sum(1), q), scan=np.quantile(g.scan(z2_null)[0], q))
        del z2_null

        # Deterministic image of the smooth lens through M (for matched-filter templates).
        clean_obs_smooth = _obs_for(method, scene.downsample(scene.hr_smooth)[None], scene.hr_smooth[None])
        out_smooth = method(clean_obs_smooth)[0]

        tpr = {s: np.zeros((len(masses), len(pos), len(pos))) for s in STATS}
        for k, c in enumerate(cells):
            hr_c = clean_hr[c]
            s_tmpl = method(_obs_for(method, scene.downsample(hr_c)[None], hr_c[None]))[0] - out_smooth
            w = (s_tmpl / v0)[m]
            norm = np.sqrt(max(float((s_tmpl[m] * w).sum()), 1e-30))
            thr_mf = np.quantile(r_null[:, m] @ w / norm, q)   # template-specific null quantile
            px, py = g.peak_location(s_tmpl)

            r = method(_obs_for(method, *scene.observe(hr_c, cfg.n_signal, rng))) - mu0
            z2 = r**2 / v0
            t_chi = z2[:, m].sum(1)
            t_scan, sx, sy = g.scan(z2)
            t_mf = r[:, m] @ w / norm
            near = np.hypot(sx - px, sy - py) <= cfg.loc_radius

            im, iy, ix = c
            tpr["chi2"][c] = np.mean(t_chi > thr["chi2"])
            tpr["scan"][c] = np.mean(t_scan > thr["scan"])
            tpr["scan_loc"][c] = np.mean((t_scan > thr["scan"]) & near)
            tpr["matched"][c] = np.mean(t_mf > thr_mf)
            if (k + 1) % max(1, len(cells) // 5) == 0:
                progress(f"[{method.name}] {k + 1}/{len(cells)} cells")

        # Empirical FPR check on fresh null data (should be ~cfg.fpr; deviates if calibration is off).
        r_chk = method(_obs_for(method, *scene.observe(scene.hr_smooth, cfg.n_null_thr, rng))) - mu0
        z2_chk = r_chk**2 / v0
        fpr_emp = dict(chi2=float(np.mean(z2_chk[:, m].sum(1) > thr["chi2"])),
                       scan=float(np.mean(g.scan(z2_chk)[0] > thr["scan"])))
        results["methods"][method.name] = dict(tpr=tpr, thresholds={k: float(v) for k, v in thr.items()},
                                               fpr_check=fpr_emp, output_grid=method.output_grid)
        progress(f"[{method.name}] done; held-out FPR {fpr_emp}")
    return results


def min_detectable_mass(tpr: np.ndarray, masses: np.ndarray, level: float = 0.5) -> np.ndarray:
    """Per position, the smallest mass whose TPR >= level (NaN if none). tpr: (n_mass, ny, nx)."""
    out = np.full(tpr.shape[1:], np.nan)
    order = np.argsort(masses)
    for i in order[::-1]:  # descending, so the last write is the smallest passing mass
        out = np.where(tpr[i] >= level, masses[i], out)
    return out
