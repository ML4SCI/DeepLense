# Benchmarking Dark-Matter Subhalo Recovery in DeepLense Super-Resolution

Implements [issue #266](https://github.com/ML4SCI/DeepLense/issues/266): a reproducible benchmark that asks
whether a super-resolution (SR) method helps or hurts the detection of a single dark-matter subhalo
in a strong-lens image, **at a fixed false-positive rate**.

PSNR/SSIM (what earlier DeepLense SR projects report) can't answer this. A network can raise PSNR
by sharpening arcs while erasing a ~1% flux perturbation, or by inventing structure that looks like
one. This benchmark measures the scientific quantity directly: how often the subhalo is detected
(true-positive rate, TPR) when every method's false alarms are held to the same level.

## Design

| Element | Choice |
|---|---|
| Lens | SIE (θ_E = 1.2″) + external shear, z_l = 0.5, held **fixed** |
| Source | elliptical Sérsic, z_s = 1.0, held **fixed** |
| Subhalo | one NFW, M200 ∈ {1e8 … 1e10} M☉, c = 15, on a 9×9 grid over ±2″ |
| Observation | HR grid 128 px × 0.04″ → PSF (FWHM 0.10″) → 2× block-average → LR 64 px + Gaussian noise (peak S/N 30) |
| Methods | `native_lr` (no SR), `bicubic`, `hr_oracle` (same exposure with HR pixels = upper bound), plus any SR model via plug-in |
| Paired data | every method sees the **identical** noise realisations; LR and HR observations are the same exposure (HR noise block-averages exactly to LR noise) |

**Detection at a common FPR.** For each method M:
1. From smooth-lens exposures, estimate `mu0 = E[M(obs)]` and `v0 = Var[M(obs)]` per pixel. This is the
   no-subhalo image *as M renders it*, including any bias or texture a network adds.
2. On an independent null set, set each statistic's threshold at the (1 − FPR) quantile.
3. On subhalo exposures, TPR is the fraction of exposures above the threshold. A held-out null set reports the realised FPR.

Because thresholds come from the method's own null outputs, a network that hallucinates subhalo-like
features pays for it with a higher threshold. `tests/test_benchmark.py::test_hallucinating_method_gains_nothing_at_fixed_fpr` checks this.

**Statistics** (`r = M(obs) − mu0`, `z² = r²/v0`):

| name | knows position? | what it measures |
|---|---|---|
| `chi2` | no | Σ z² over the lensed-arc mask: is anything wrong with the image? |
| `scan` | no | max of Gaussian-smoothed (z² − 1) on the arc: is anything wrong *somewhere*? |
| `scan_loc` | no | `scan` detections whose peak lies within 0.25″ of the true perturbation peak; the gap `scan − scan_loc` gives the **spurious/mislocalised** detections |
| `matched` | yes | matched filter with template `M(clean_sub) − M(clean_smooth)`: an optimistic upper bound |

## Run

```bash
pip install -r requirements.txt
python run_benchmark.py --quick --out results_quick     # ~20 s smoke test
python run_benchmark.py --out results                   # full grid, ~2 min on 2 CPU cores
python -m pytest -q tests                               # 6 sanity tests
```

Benchmark your own SR model (fGAN, diffusion, RCAN, …): edit the three marked lines in
`examples/torch_sr_adapter.py`, then

```bash
python run_benchmark.py --method examples/torch_sr_adapter.py --out results
```

Outputs in `--out`: `summary.json` (TPR vs mass, thresholds, held-out FPR), `tpr.npz` (full maps),
and for each statistic `tpr_maps_*.png` (method × mass sensitivity maps over the lens),
`min_detectable_mass_*.png` (lowest M200 with TPR ≥ 0.5 at each position) and `tpr_vs_mass_*.png`.

## Baseline results (included in `results/`, FPR = 0.05, seed 0)

Mean TPR over the 81 positions:

| M200 [M☉] | 1e8 | 3e8 | 1e9 | 3e9 | 1e10 |
|---|---|---|---|---|---|
| native_lr, chi2 | 0.06 | 0.07 | 0.10 | 0.47 | 1.00 |
| bicubic, chi2 | 0.05 | 0.06 | 0.10 | 0.60 | 1.00 |
| hr_oracle, chi2 | 0.06 | 0.06 | 0.07 | 0.22 | 1.00 |
| native_lr / bicubic, matched | 0.13 | 0.35 | 0.95 | 1.00 | 1.00 |
| hr_oracle, matched | 0.14 | 0.38 | 0.96 | 1.00 | 1.00 |

Held-out FPR across methods/statistics: 0.039–0.060, consistent with 0.05 for 1000 null samples (±0.007 SE).

What these numbers show:
* **Interpolation adds no information.** Bicubic and native LR have identical matched-filter TPR. Any
  SR model that beats native LR on `matched` is either recovering real information (only possible
  through a learned prior) or exposing a flaw in the calibration. Treat such a result with suspicion.
* **Blind detection depends on the detector, not on resolution.** Bicubic beats native LR on `chi2` at 3e9
  (0.60 vs 0.47), and the HR oracle is *worse* (0.22) even though it holds strictly more information.
  Blind χ² sums noise over more, noisier pixels, and interpolation acts as a spatial smoothing filter.
  So "SR helps detection" claims must state which detector was used.
* The gap between the blind (`chi2`, `scan`) and position-aware (`matched`) curves is the ~10× in mass
  that a real search loses by not knowing where to look.

## Limitations (read before over-interpreting)

* **Fixed macro model.** As the issue specifies, the lens and source are known exactly. In a real
  analysis the smooth model is refit, and it absorbs much of the signal from massive *off-arc* subhalos
  (those far from the arc act like a change of macro parameters). Sensitivity away from the arc is
  therefore optimistic. `scan_loc` is the more conservative number. Refitting the macro model is the natural next step.
* One lens configuration, one source, Gaussian noise, Gaussian PSF, no lens light, no line-of-sight halos.
  Repeat over several lens/source draws before generalising.
* No trained SR weights are included in this repo (the existing SR projects ship notebooks, not checkpoints),
  so the learned-method rows have to be produced by plugging models in through the adapter.
* The SR model must be applied to LR images generated by *this* forward model. If its training
  degradation differed (blur, noise level, normalisation), the result measures domain shift as well as SR quality.
