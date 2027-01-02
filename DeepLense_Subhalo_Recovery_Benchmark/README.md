# Subhalo Recovery Benchmark for DeepLense Super-Resolution

Does super-resolution keep the small distortions a dark-matter subhalo leaves in a strong lens, or does it smooth them away, or invent new ones?

Image-quality scores such as PSNR, SSIM and classification accuracy on whole datasets can't answer that. This benchmark injects one subhalo at a time into a fixed lens and asks, for each method: **at a fixed false-positive rate, how often is the subhalo detected?** Repeating this over a grid of subhalo masses and positions gives a sensitivity map for each method.

Tracks [ML4SCI/DeepLense#266](https://github.com/ML4SCI/DeepLense/issues/266).

## How it works

1. **Paired simulations** ([`simulate.py`](subhalo_benchmark/simulate.py)). One lens and one source stay fixed: an SIS main halo of 10¹² M☉ at z = 0.5 and a Sérsic source at z = 1.0, observed with the Euclid VIS 6-year coadd at 64×64 (0.101″/px) and 128×128 (0.0505″/px). The *smooth* image has no subhalo. A *subhalo* image adds one point-mass subhalo of mass M at position (x, y). This is the "model 2" setup from [`DeepLense_Physics_Informed_Super_Resolution_Anirudh_Shankar/Simulations`](../DeepLense_Physics_Informed_Super_Resolution_Anirudh_Shankar/Simulations), including its Einstein-radius convention, so the pretrained fGAN weights get images like the ones they were trained on. Noiseless images are rendered once. Poisson and background noise are added separately from seeded generators, so every realisation can be regenerated.

2. **Methods** ([`methods.py`](subhalo_benchmark/methods.py))

   | Name | Input | Output | Role |
   |---|---|---|---|
   | `native_lr` | 64×64 observation | itself | floor |
   | `bicubic` | 64×64 observation | 128×128 | classical baseline |
   | `fgan` | 64×64 observation | 128×128 | physics-informed fGAN (`fGAN/Weights_2.pt`), same inference steps as `fGAN/Evaluation.ipynb` |
   | `hr_truth` | independent 128×128 observation | itself | ceiling |

   Adding a method means subclassing `Method`. Outputs can use any scale, because each method is calibrated separately.

3. **Detection at a matched false-positive rate** ([`detection.py`](subhalo_benchmark/detection.py)). For each method, smooth-lens noise realisations are split into three disjoint sets:
   - *fit*: per-pixel mean and variance of that method's output, which is the null model;
   - *calibrate*: sets the detection threshold so the expected false-positive rate is at most the target (default 5%);
   - *test*: checks the false-positive rate actually achieved, which is reported next to every result.

   Two test statistics are reported:
   - **`chi2` (blind)**: variance-weighted squared deviation from the null mean. It needs no knowledge of the subhalo.
   - **`matched` (oracle)**: projection onto the expected subhalo signal, estimated from subhalo realisations kept separate from the test set. It is an upper bound on what any linear detector could recover from that method's output.

   Because each method's own smooth outputs set its threshold, a method that adds artefacts doesn't get a free pass. Artefacts that also appear on smooth lenses raise that method's threshold. Artefacts that only appear with a subhalo show up as detections.

4. **Sensitivity maps** ([`sensitivity.py`](subhalo_benchmark/sensitivity.py)). Detection probability, with 95% Wilson intervals, for every mass × position cell, method and statistic.

## Running it

```bash
pip install -r requirements.txt
python run_benchmark.py --quick                  # about 1-2 minutes on a CPU
python run_benchmark.py                          # default grid, see below
python run_benchmark.py --methods native_lr bicubic --masses 1e8 1e9 --fpr 0.01
pytest                                           # 30 tests
```

Outputs go to `results/`: `sensitivity.npz` (all maps and intervals, including the held-out FPR of every cell), `sensitivity.json` (configuration, held-out FPR summary and detection summary), and figures `sensitivity_maps_{chi2,matched}.png` and `sensitivity_vs_mass_{chi2,matched}.png`.

Default run: masses 10⁷, 10⁸, 10⁹ and 10¹⁰ M☉, an 11×11 position grid over ±2″, and FPR = 0.05. Each method uses 300 / 400 / 400 smooth realisations (fit / calibrate / test), and each cell uses 50 template and 100 test realisations.

## Results (default run)

Mean detection probability over the 121 positions, at FPR = 0.05 (45 minutes on CPU; full numbers in [`figures/sensitivity.json`](figures/sensitivity.json)). The last two columns are the held-out FPR on smooth images, averaged over and maximised over the 484 mass × position cells:

| Method | Statistic | 10⁷ M☉ | 10⁸ M☉ | 10⁹ M☉ | 10¹⁰ M☉ | Mean test FPR | Max test FPR |
|---|---|---|---|---|---|---|---|
| `native_lr` | matched | 0.05 | 0.10 | **1.00** | 1.00 | 0.050 | 0.090 |
| `bicubic` | matched | 0.05 | 0.12 | **1.00** | 1.00 | 0.050 | 0.115 |
| `fgan` | matched | 0.05 | 0.05 | **0.18** | 0.94 | 0.046 | 0.083 |
| `hr_truth` | matched | 0.05 | 0.07 | 0.97 | 1.00 | 0.049 | 0.110 |
| `native_lr` | chi2 | 0.06 | 0.07 | 0.69 | 1.00 | 0.048 | same in every cell |
| `bicubic` | chi2 | 0.07 | 0.07 | 0.77 | 1.00 | 0.063 | same in every cell |
| `fgan` | chi2 | 0.06 | 0.06 | 0.12 | 0.97 | 0.053 | same in every cell |
| `hr_truth` | chi2 | 0.03 | 0.03 | 0.39 | 1.00 | 0.023 | same in every cell |

![Sensitivity maps, matched statistic](figures/sensitivity_maps_matched.png)

![Detection probability against mass](figures/sensitivity_vs_mass_matched.png)

What this run shows:

- **fGAN loses most subhalo information at 10⁹ M☉.** In the raw 64×64 image, a 10⁹ M☉ subhalo is detected almost everywhere on the grid (matched: 1.00). In the fGAN output it is detected 18% of the time on average, mostly where it sits on the arcs. At 10¹⁰ M☉ fGAN recovers most cells, but not those near the lens centre. Because each method's threshold comes from its own smooth outputs, this is a loss of signal, not a calibration effect. *A likely cause, not yet verified:* fGAN re-lenses a parametric Sérsic source through a deflection field whose tangential component `alpha_scaling` limits to ±0.0014″, while a 10⁹ M☉ point mass perturbs deflections by a few hundredths of an arcsecond.
- **Bicubic neither helps nor hurts.** It is a fixed linear map of the low-resolution image, so it cannot add information. Its slightly higher rates at 10⁸ M☉ come from the detector's diagonal noise model fitting smoothed images a little better.
- **The `hr_truth` "ceiling" is not higher than the low-resolution image in this setup.** Like the existing DeepLense HR data, it uses the same Euclid PSF (FWHM 0.16″) with half-size pixels, so it adds read noise per pixel without resolving anything new. A real ceiling needs a sharper PSF. The blind `chi2` statistic also loses power on it because it averages over four times as many noisy pixels; the matched statistic doesn't have that problem.
- **10⁷ M☉ is undetectable for every method**, and 10⁸ M☉ is only marginally detectable, close to the arcs. The transition happens between 10⁸ and 10⁹ M☉ for this lens and depth.
- **The false-positive rate holds.** It is measured on 400 held-out smooth images (binomial σ ≈ 0.011).
  - `chi2` uses one threshold and one set of held-out scores for every cell, so its FPR is a single number per method: 0.048–0.063, except `hr_truth` at 0.023, which errs on the conservative side.
  - `matched` builds a new template and threshold in every cell, so its FPR varies from cell to cell. The table gives the mean (0.046–0.050) and the maximum (0.083–0.115), and [`figures/sensitivity.json`](figures/sensitivity.json) adds the 50th/90th/99th percentiles. Every run also writes the full per-cell FPR maps to `results/sensitivity.npz` (as `<method>__<statistic>__test_fpr`), for anyone who wants to apply their own threshold.
  - This spread is what an exactly calibrated test gives. Each cell's threshold is set on 400 calibration images and checked on 400 test images, so its FPR scatters with σ ≈ 0.015 (observed: 0.010–0.015).
  - To check the maxima, the 800 calibration and test images were pooled and re-split at random 2000 times. Every cell shared each split, as in the benchmark. The largest cell was typically 0.09–0.10, and at most 0.11–0.12 in 95% of re-splits. The observed maxima are within that range.

## Limitations and next steps

- **Diffusion is not included yet.** The repository has no trained diffusion checkpoint for this setup. [`Difflense_Aleksandr_Duplinskii`](../Difflense_Aleksandr_Duplinskii) was trained on Mejiro/Roman images, not this Euclid configuration. Adding it needs a model trained on (or fine-tuned to) these simulations, wrapped as a `Method`.
- **Point-mass subhalos.** These match the existing DeepLense CDM simulations (`make_old_cdm`), but a point mass is more concentrated and deflects light further out than a truncated NFW subhalo. Using pyHalo/lenstronomy TNFW profiles is a natural next step.
- **A real high-resolution ceiling.** Rendering `hr_truth` with a sharper PSF (for example HST-like) would give an actual upper bound for SR methods to aim at.
- **Testing the fGAN hypothesis.** Rerunning with a wider `alpha_t` range, or swapping in fGAN's raw predicted deflection field as the "output", would show whether the tangential limit explains the information loss.
- **One lens, one source.** Results are conditional on this lens–source configuration. Repeating over several configurations would show how much the conclusions depend on the arc geometry.
- **Diagonal noise model.** The detector ignores correlations between pixels. That costs power, especially for super-resolved outputs, but the false-positive rate stays valid because thresholds are set empirically.
- **From detections to physics.** Detection probabilities over mass and position are the selection function needed to turn detections and non-detections into constraints on the subhalo mass function.
