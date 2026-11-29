"""
Run the subhalo injection-recovery benchmark and write sensitivity maps.

    python run_benchmark.py --quick                      # few-minute smoke run
    python run_benchmark.py --methods native_lr bicubic fgan hr_truth
"""

import argparse
import json
import os

from subhalo_benchmark import BenchmarkConfig, build_methods, run_benchmark
from subhalo_benchmark.methods import AVAILABLE_METHODS
from subhalo_benchmark.plotting import plot_detection_vs_mass, plot_sensitivity_maps


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--methods", nargs="+", default=["native_lr", "bicubic", "fgan", "hr_truth"],
                        choices=sorted(AVAILABLE_METHODS))
    parser.add_argument("--quick", action="store_true", help="Small grid and sample sizes")
    parser.add_argument("--fpr", type=float, help="Target false-positive rate")
    parser.add_argument("--masses", type=float, nargs="+", help="Subhalo masses in solar masses")
    parser.add_argument("--grid-points", type=int, help="Positions per axis")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--out", default="results", help="Output directory")
    args = parser.parse_args()

    config = BenchmarkConfig.quick() if args.quick else BenchmarkConfig()
    for key in ("fpr", "masses", "grid_points", "seed"):
        if getattr(args, key) is not None:
            setattr(config, key, getattr(args, key))

    os.makedirs(args.out, exist_ok=True)
    print(f"Methods: {', '.join(args.methods)}")
    print(f"{len(config.masses)} masses x {config.grid_points}^2 positions, FPR = {config.fpr}")
    result = run_benchmark(build_methods(args.methods), config)

    prefix = os.path.join(args.out, "sensitivity")
    result.save(prefix)
    for statistic in ("chi2", "matched"):
        plot_sensitivity_maps(result, statistic, path=f"{prefix}_maps_{statistic}.png")
        plot_detection_vs_mass(result, statistic, path=f"{prefix}_vs_mass_{statistic}.png")

    print(f"\nFinished in {result.runtime_s:.0f}s; results in {args.out}/")
    print(json.dumps(result.summary(), indent=1))


if __name__ == "__main__":
    main()
