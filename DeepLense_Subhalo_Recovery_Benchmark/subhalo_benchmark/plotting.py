"""Figures for a ``SensitivityResult``."""

import numpy as np


def plot_sensitivity_maps(result, statistic="chi2", path=None):
    """
    One panel per (method, mass): detection probability at each subhalo
    position, with the main lens's Einstein ring drawn for reference.
    """
    import matplotlib.pyplot as plt

    methods, masses = result.method_names, result.config.masses
    half = result.config.grid_half_width
    step = (result.positions[1] - result.positions[0]) / 2 if len(result.positions) > 1 else 0.5
    extent = [-half - step, half + step, -half - step, half + step]

    fig, axes = plt.subplots(len(methods), len(masses), figsize=(3 * len(masses) + 1, 3 * len(methods)),
                             squeeze=False, constrained_layout=True)
    ring = np.linspace(0, 2 * np.pi, 200)
    for i, name in enumerate(methods):
        for k, mass in enumerate(masses):
            ax = axes[i, k]
            im = ax.imshow(result.detection_rate[name][statistic][k], origin="lower", extent=extent,
                           vmin=0, vmax=1, cmap="viridis")
            ax.plot(result.main_theta_E * np.cos(ring), result.main_theta_E * np.sin(ring),
                    color="white", lw=0.8, ls="--")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(f"$M_{{sub}}$ = {mass:.0e} $M_\\odot$")
            if k == 0:
                ax.set_ylabel(name)
    fig.colorbar(im, ax=axes, shrink=0.8, label=f"Detection probability at FPR = {result.config.fpr}")
    fig.suptitle(f"Subhalo sensitivity ({statistic} statistic); dashed: main-lens Einstein radius")
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def plot_detection_vs_mass(result, statistic="chi2", path=None):
    """Detection probability averaged over positions, against subhalo mass."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 3.5), constrained_layout=True)
    for name in result.method_names:
        rate = result.detection_rate[name][statistic].mean(axis=(1, 2))
        ax.plot(result.config.masses, rate, marker="o", label=name)
    ax.axhline(result.config.fpr, color="grey", ls=":", label="FPR")
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.set_xlabel(r"Subhalo mass [$M_\odot$]")
    ax.set_ylabel("Mean detection probability")
    ax.set_title(f"{statistic} statistic, averaged over the grid")
    ax.legend(fontsize=8)
    if path:
        fig.savefig(path, dpi=150)
    return fig
