"""
Sensitivity maps: detection probability over a grid of subhalo masses and
positions, for every method, at one matched false-positive rate.
"""

import json
import time
from dataclasses import dataclass, field, asdict

import numpy as np

from .detection import MatchedFPRDetector, STATISTICS
from .simulate import LensConfig, PairedLensSimulator, Subhalo

# Roles used to derive independent, reproducible noise seeds.
_NULL_FIT, _NULL_CAL, _NULL_TEST, _SIGNAL = 0, 1, 2, 3
_LR, _HR = 0, 1


@dataclass
class BenchmarkConfig:
    masses: list = field(default_factory=lambda: [1e7, 1e8, 1e9, 1e10])
    # Subhalo positions form a square grid in the lens plane, in arcsec.
    grid_half_width: float = 2.0
    grid_points: int = 11
    fpr: float = 0.05
    n_null_fit: int = 300
    n_null_calibration: int = 400
    n_null_test: int = 400
    n_signal_template: int = 50
    n_signal_test: int = 100
    seed: int = 266
    lens: LensConfig = field(default_factory=LensConfig)

    @classmethod
    def quick(cls):
        """Small preset for smoke tests and CI; not for drawing conclusions."""
        return cls(masses=[1e9, 1e10], grid_half_width=1.5, grid_points=5, n_null_fit=60,
                   n_null_calibration=100, n_null_test=100, n_signal_template=20, n_signal_test=40)

    def positions(self):
        axis = np.linspace(-self.grid_half_width, self.grid_half_width, self.grid_points)
        return axis

    def to_dict(self):
        d = asdict(self)
        d["lens"] = self.lens.to_dict()
        return d


def _seed(base, role, *keys):
    return np.random.SeedSequence(base, spawn_key=(role, *keys))


def _noisy(sim, rendered, base_seed, role, count, cell=0):
    lr = np.stack([sim.add_noise(rendered.lr, _seed(base_seed, role, cell, i, _LR), "lr") for i in range(count)])
    hr = np.stack([sim.add_noise(rendered.hr, _seed(base_seed, role, cell, i, _HR), "hr") for i in range(count)])
    return lr, hr


def run_benchmark(methods, config=None, simulator=None, progress=True):
    """
    :param methods: List of ``methods.Method`` instances
    :param config: ``BenchmarkConfig``
    :param simulator: Optional pre-built ``PairedLensSimulator``
    :return: ``SensitivityResult``
    """
    config = config or BenchmarkConfig()
    if config.n_null_test < 1:
        raise ValueError("n_null_test must be at least 1 to measure the held-out false-positive rate.")
    if len(config.masses) == 0 or config.grid_points < 1:
        raise ValueError("The mass/position grid is empty: give at least one mass and grid_points >= 1.")
    sim = simulator or PairedLensSimulator(config.lens)
    axis = config.positions()
    shape = (len(config.masses), len(axis), len(axis))
    start = time.time()

    smooth = sim.render(None)
    null_sets = {
        role: _noisy(sim, smooth, config.seed, role, n)
        for role, n in ((_NULL_FIT, config.n_null_fit), (_NULL_CAL, config.n_null_calibration),
                        (_NULL_TEST, config.n_null_test))
    }

    detectors = {}
    for method in methods:
        outputs = {role: method(*null_sets[role]) for role in null_sets}
        detectors[method.name] = MatchedFPRDetector(
            outputs[_NULL_FIT], outputs[_NULL_CAL], outputs[_NULL_TEST], fpr=config.fpr
        )

    rates = {m.name: {s: np.full(shape, np.nan) for s in STATISTICS} for m in methods}
    lower = {m.name: {s: np.full(shape, np.nan) for s in STATISTICS} for m in methods}
    upper = {m.name: {s: np.full(shape, np.nan) for s in STATISTICS} for m in methods}
    fpr_maps = {m.name: {s: np.full(shape, np.nan) for s in STATISTICS} for m in methods}

    n_cells = int(np.prod(shape))
    n_signal = config.n_signal_template + config.n_signal_test
    for cell in range(n_cells):
        k, iy, ix = np.unravel_index(cell, shape)
        subhalo = Subhalo(mass=config.masses[k], x=float(axis[ix]), y=float(axis[iy]))
        lr, hr = _noisy(sim, sim.render(subhalo), config.seed, _SIGNAL, n_signal, cell=cell)
        for method in methods:
            out = method(lr, hr)
            template, test = out[:config.n_signal_template], out[config.n_signal_template:]
            for statistic in STATISTICS:
                result = detectors[method.name].evaluate(
                    test, statistic=statistic, signal_template=template if statistic == "matched" else None
                )
                rates[method.name][statistic][k, iy, ix] = result.detection_rate
                lower[method.name][statistic][k, iy, ix] = result.detection_ci[0]
                upper[method.name][statistic][k, iy, ix] = result.detection_ci[1]
                fpr_maps[method.name][statistic][k, iy, ix] = result.test_fpr
        if progress and (cell + 1) % max(1, n_cells // 20) == 0:
            print(f"  {cell + 1}/{n_cells} grid cells ({time.time() - start:.0f}s)", flush=True)

    # Every cell is filled above, and each value is a fraction of n_null_test >= 1
    # images, so a NaN here would mean a bug, not a property of the data.
    assert not any(np.isnan(m).any() for d in fpr_maps.values() for m in d.values())

    return SensitivityResult(
        config=config,
        method_names=[m.name for m in methods],
        positions=axis,
        main_theta_E=sim.main_theta_E,
        detection_rate=rates,
        ci_lower=lower,
        ci_upper=upper,
        test_fpr={m: {s: float(np.mean(v)) for s, v in d.items()} for m, d in fpr_maps.items()},
        test_fpr_map=fpr_maps,
        runtime_s=time.time() - start,
    )


@dataclass
class SensitivityResult:
    config: BenchmarkConfig
    method_names: list
    positions: np.ndarray
    main_theta_E: float
    detection_rate: dict
    ci_lower: dict
    ci_upper: dict
    # Held-out false-positive rate, averaged over grid cells.
    test_fpr: dict
    # Held-out false-positive rate per grid cell, shape (mass, y, x) like detection_rate.
    test_fpr_map: dict
    runtime_s: float

    def fpr_summary(self, name, statistic):
        """
        Held-out false-positive rate across grid cells, for the JSON report.

        ``matched`` builds a new template and threshold in every cell, so its FPR
        differs between cells and a mean alone could hide cells above the target.
        ``chi2`` uses one threshold and one set of held-out scores for all cells,
        so its FPR is the same everywhere and one value describes it.
        """
        fpr_map = self.test_fpr_map[name][statistic]
        if statistic == "chi2":
            return {
                "mean": float(np.mean(fpr_map)),
                "note": "Threshold shared by all cells, so the held-out FPR is the same in every cell.",
            }
        p50, p90, p99 = np.percentile(fpr_map, [50, 90, 99])
        return {
            "mean": float(np.mean(fpr_map)),
            "max": float(np.max(fpr_map)),
            "p50": float(p50),
            "p90": float(p90),
            "p99": float(p99),
            "n_cells": int(fpr_map.size),
        }

    def summary(self):
        """Mean detection probability per method, statistic and mass."""
        rows = []
        for name in self.method_names:
            for statistic in STATISTICS:
                for k, mass in enumerate(self.config.masses):
                    rows.append({
                        "method": name,
                        "statistic": statistic,
                        "mass": mass,
                        "mean_detection_rate": float(np.mean(self.detection_rate[name][statistic][k])),
                        "max_detection_rate": float(np.max(self.detection_rate[name][statistic][k])),
                        "mean_held_out_fpr": self.test_fpr[name][statistic],
                    })
        return rows

    def save(self, path_prefix):
        arrays = {"positions": self.positions, "masses": np.asarray(self.config.masses)}
        for name in self.method_names:
            for statistic in STATISTICS:
                arrays[f"{name}__{statistic}__rate"] = self.detection_rate[name][statistic]
                arrays[f"{name}__{statistic}__ci_lower"] = self.ci_lower[name][statistic]
                arrays[f"{name}__{statistic}__ci_upper"] = self.ci_upper[name][statistic]
                arrays[f"{name}__{statistic}__test_fpr"] = self.test_fpr_map[name][statistic]
        np.savez_compressed(path_prefix + ".npz", **arrays)
        meta = {
            "config": self.config.to_dict(),
            "methods": self.method_names,
            "main_theta_E_arcsec": self.main_theta_E,
            "runtime_s": self.runtime_s,
            "held_out_fpr": {
                name: {statistic: self.fpr_summary(name, statistic) for statistic in STATISTICS}
                for name in self.method_names
            },
            "summary": self.summary(),
        }
        with open(path_prefix + ".json", "w") as f:
            json.dump(meta, f, indent=2, allow_nan=False)
