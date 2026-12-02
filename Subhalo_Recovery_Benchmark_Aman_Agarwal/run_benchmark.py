"""CLI: run the subhalo-recovery benchmark and write sensitivity maps.

    python run_benchmark.py --out results/                      # native, bicubic, HR oracle
    python run_benchmark.py --method examples/torch_sr_adapter.py --out results/   # + your SR model
    python run_benchmark.py --quick --out results_quick/        # small smoke run (~1 min)
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from subhalo_bench.benchmark import STATS, BenchConfig, min_detectable_mass, run_benchmark
from subhalo_bench.methods import Bicubic, HROracle, Native, load_method_file
from subhalo_bench.simulate import LensScene, SceneConfig


def plot_results(res, scene, out_dir, stat):
    names = list(res["methods"])
    masses, pos = res["masses"], res["positions"]
    step = pos[1] - pos[0] if len(pos) > 1 else 1.0
    ext = [pos[0] - step / 2, pos[-1] + step / 2, pos[0] - step / 2, pos[-1] + step / 2]
    fov = (scene.cfg.n_hr / 2) * scene.cfg.pix_hr

    # 1) TPR maps: rows = methods, cols = masses
    fig, axes = plt.subplots(len(names), len(masses), figsize=(2.3 * len(masses), 2.3 * len(names)),
                             squeeze=False, constrained_layout=True)
    for i, n in enumerate(names):
        t = res["methods"][n]["tpr"][stat]
        for j, mval in enumerate(masses):
            ax = axes[i, j]
            ax.imshow(scene.hr_smooth, origin="lower", cmap="gray", extent=[-fov, fov, -fov, fov])
            im = ax.imshow(t[j], origin="lower", extent=ext, cmap="magma", vmin=0, vmax=1, alpha=0.75)
            ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(f"M = {mval:.0e}", fontsize=9)
            if j == 0:
                ax.set_ylabel(n, fontsize=9)
    fig.colorbar(im, ax=axes, shrink=0.7, label=f"TPR @ FPR={res['fpr']} ({stat})")
    fig.savefig(os.path.join(out_dir, f"tpr_maps_{stat}.png"), dpi=130)
    plt.close(fig)

    # 2) Minimum detectable mass (TPR >= 0.5) per position
    fig, axes = plt.subplots(1, len(names), figsize=(3.2 * len(names), 3.2), squeeze=False, constrained_layout=True)
    for i, n in enumerate(names):
        mdm = np.log10(min_detectable_mass(res["methods"][n]["tpr"][stat], masses))
        ax = axes[0, i]
        ax.imshow(scene.hr_smooth, origin="lower", cmap="gray", extent=[-fov, fov, -fov, fov])
        im = ax.imshow(mdm, origin="lower", extent=ext, cmap="viridis_r",
                       vmin=np.log10(masses.min()), vmax=np.log10(masses.max()), alpha=0.8)
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
        ax.set_title(n, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axes, shrink=0.8, label="log10 min detectable M200 [M_sun] (blank = none)")
    fig.savefig(os.path.join(out_dir, f"min_detectable_mass_{stat}.png"), dpi=130)
    plt.close(fig)

    # 3) Sky-averaged TPR vs mass
    fig, ax = plt.subplots(figsize=(4.5, 3.3), constrained_layout=True)
    for n in names:
        ax.plot(masses, res["methods"][n]["tpr"][stat].mean(axis=(1, 2)), "o-", label=n)
    ax.axhline(res["fpr"], color="k", ls=":", lw=1, label="FPR")
    ax.set_xscale("log"); ax.set_xlabel("subhalo M200 [M_sun]"); ax.set_ylabel("mean TPR over positions")
    ax.set_ylim(0, 1); ax.legend(fontsize=8); ax.set_title(stat)
    fig.savefig(os.path.join(out_dir, f"tpr_vs_mass_{stat}.png"), dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="results")
    p.add_argument("--method", action="append", default=[], help="python file exposing build_method()")
    p.add_argument("--no-oracle", action="store_true")
    p.add_argument("--quick", action="store_true", help="tiny grid for a smoke test")
    p.add_argument("--factor", type=int, default=2)
    p.add_argument("--peak-snr", type=float, default=30.0)
    p.add_argument("--fpr", type=float, default=0.05)
    p.add_argument("--grid-n", type=int, default=9)
    p.add_argument("--n-signal", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    scene = LensScene(SceneConfig(factor=a.factor, peak_snr=a.peak_snr))
    bc = BenchConfig(fpr=a.fpr, grid_n=a.grid_n, n_signal=a.n_signal, seed=a.seed)
    if a.quick:
        bc = BenchConfig(masses=(1e8, 1e9, 1e10), grid_n=5, n_signal=32, n_null_ref=256, n_null_thr=400,
                         fpr=a.fpr, seed=a.seed)

    methods = [Native(), Bicubic(a.factor)]
    methods += [load_method_file(f) for f in a.method]
    if not a.no_oracle:
        methods.append(HROracle())

    os.makedirs(a.out, exist_ok=True)
    res = run_benchmark(scene, methods, bc)

    flat = {"masses": res["masses"], "positions": res["positions"]}
    for n, d in res["methods"].items():
        for s, t in d["tpr"].items():
            flat[f"{n}__{s}"] = t
    np.savez_compressed(os.path.join(a.out, "tpr.npz"), **flat)

    summary = dict(scene=dict(vars(scene.cfg)), bench=dict(vars(bc)), sigma_lr=res["sigma_lr"], fpr=res["fpr"], methods={})
    for n, d in res["methods"].items():
        summary["methods"][n] = dict(
            fpr_check=d["fpr_check"], thresholds=d["thresholds"],
            mean_tpr_by_mass={s: dict(zip([f"{m:.0e}" for m in res["masses"]],
                                          np.round(d["tpr"][s].mean(axis=(1, 2)), 3).tolist())) for s in STATS})
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=lambda o: list(o) if isinstance(o, tuple) else str(o))

    for s in STATS:
        plot_results(res, scene, a.out, s)
    print(json.dumps(summary["methods"], indent=2))


if __name__ == "__main__":
    main()
