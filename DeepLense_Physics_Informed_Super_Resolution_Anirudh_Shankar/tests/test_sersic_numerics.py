"""
Numerical-stability tests for ``SersicProfiler`` (GitHub issue #255).

Covers all six model families (DC, GAN, RCAN, sparse, fGAN, vanilla):

1. ``sersic_law`` must have finite autograd gradients everywhere, including at R = 0
   (x == x_center and y == y_center) and for n_sersic = 0.5, 1.0 and 4.0, while its forward
   values for R > 0 still match the exact Sersic formula.
2. The min-max scaling in ``create_lensing`` / ``create_sersic`` must stay finite (and map
   constant rows to 0) when max == min, with finite gradients.

``TestOriginalLogicFails`` re-implements the *original* expressions to document the root
cause; it does not touch the repository code.

Run from this directory with:  python -m pytest tests -q
"""
import importlib.util
import inspect
import pathlib
import sys
from functools import lru_cache

import pytest
import torch

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

ROOT = pathlib.Path(__file__).resolve().parents[1]
FAMILIES = ["DC", "GAN", "RCAN", "sparse", "fGAN", "vanilla"]
N_VALUES = [0.5, 1.0, 4.0]
DTYPES = [torch.float32, torch.float64]
HALF_DTYPES = [torch.float16, torch.bfloat16]
GRAD_NAMES = ("x", "y", "x_center", "y_center", "R_sersic", "amp", "n_sersic")

# Sersic centre and sample points. The first point sits exactly on the centre (R = 0);
# the others are at R = 0.002 ... 1.5 arcsec.
CENTER = (0.3, -0.2)
POINTS_OFF_CENTER = [(0.1, 0.2), (-0.4, 0.3), (0.55, -0.2), (1.5, -1.1), (0.31, -0.2), (0.298, -0.2)]


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _load_models(family):
    path = ROOT / family / "models.py"
    spec = importlib.util.spec_from_file_location(f"_sersic_{family}_models", path)
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True  # do not litter the repo with __pycache__
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


def make_profiler(family, sersic_args=(1.0, 1.0, 0.25), resolution=0.05):
    module = _load_models(family)
    params = inspect.signature(module.SersicProfiler.__init__).parameters
    kwargs = {"sersic_args": list(sersic_args)}
    if "discriminators" in params:  # GAN, fGAN
        kwargs["discriminators"] = [None, None, None]
    if "feature_extractor" in params:  # fGAN
        kwargs["feature_extractor"] = None
    return module.SersicProfiler(resolution, "cpu", **kwargs)


def original_sersic(x, y, x_center, y_center, R_sersic, amp, n_sersic):
    """The Sersic law exactly as it was written before the fix."""
    b_n = 1.999 * n_sersic - 0.327
    R = torch.sqrt(torch.pow(x - x_center, 2) + torch.pow(y - y_center, 2))
    return amp * torch.pow(torch.e, -b_n * (torch.pow(R / R_sersic, 1 / n_sersic) - 1))


def original_minmax(t):
    """Per-row min-max scaling exactly as it was written before the fix."""
    B = t.shape[0]
    return (t - torch.min(t, dim=-1)[0].view(B, 1)) / (
        torch.max(t, dim=-1)[0].view(B, 1) - torch.min(t, dim=-1)[0].view(B, 1)
    )


def patched_sersic(family):
    def law(x, y, x_center, y_center, R_sersic, amp, n_sersic):
        profiler = make_profiler(family, sersic_args=[amp, n_sersic, 0.25])
        return profiler.sersic_law(x, y, x_center, y_center, R_sersic)

    return law


def eval_with_grads(law, n, dtype, include_origin, R_sersic=0.25, amp=1.3, points=None):
    """Evaluate ``law`` and backprop ``I.sum()``; returns (I, {name: grad}) for all 7 inputs."""
    if points is None:
        points = ([CENTER] if include_origin else []) + POINTS_OFF_CENTER
    leaves = {
        "x": torch.tensor([[p[0] for p in points]], dtype=dtype, requires_grad=True),
        "y": torch.tensor([[p[1] for p in points]], dtype=dtype, requires_grad=True),
        "x_center": torch.tensor([[CENTER[0]]], dtype=dtype, requires_grad=True),
        "y_center": torch.tensor([[CENTER[1]]], dtype=dtype, requires_grad=True),
        "R_sersic": torch.tensor(R_sersic, dtype=dtype, requires_grad=True),
        "amp": torch.tensor(amp, dtype=dtype, requires_grad=True),
        "n_sersic": torch.tensor(n, dtype=dtype, requires_grad=True),
    }
    intensity = law(**leaves)
    intensity.sum().backward()
    return intensity.detach(), {k: v.grad for k, v in leaves.items()}


def blob_batch(batch=3, size=16, seed=0):
    """Smooth gaussian-blob 'lensing images', shape (B, 1, size, size)."""
    g = torch.Generator().manual_seed(seed)
    centers = torch.rand(batch, 2, generator=g) * (size - 6) + 3
    ii, jj = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    imgs = [torch.exp(-((ii - cx) ** 2 + (jj - cy) ** 2) / (2 * 2.0 ** 2)) for cx, cy in centers]
    return torch.stack(imgs).unsqueeze(1).float()


def deflection(family, batch=3, size=16, seed=1):
    channels = 1 if family == "DC" else 2  # DC: radial only; others: radial + tangential
    g = torch.Generator().manual_seed(seed)
    return 0.02 * torch.randn(batch, channels, size, size, generator=g)


def run_create_lensing(family, LR, alpha, sersic_args=(1.0, 1.0, 0.25)):
    """Call ``create_lensing`` (scale 0.5 branch: no magnification) and backprop all outputs."""
    profiler = make_profiler(family, sersic_args=sersic_args)
    alpha = alpha.clone().requires_grad_(True)
    outs = profiler.create_lensing(LR, alpha, alpha, profiler.resolution, profiler.resolution, 1)
    loss = sum(o.sum() for o in outs if o.requires_grad)
    loss.backward()
    return outs, alpha.grad


def assert_all_finite(tensors, what):
    for i, t in enumerate(tensors):
        assert torch.isfinite(t).all(), f"{what}: output {i} contains NaN/Inf"


# --------------------------------------------------------------------------------------
# root cause: the original expressions really do produce NaN
# --------------------------------------------------------------------------------------
class TestOriginalLogicFails:
    @pytest.mark.parametrize("n", N_VALUES)
    def test_original_sersic_has_nan_gradients_at_origin(self, n):
        intensity, grads = eval_with_grads(original_sersic, n, torch.float32, include_origin=True)
        assert torch.isfinite(intensity).all()  # forward is fine, only backward breaks
        for name in ("x", "y", "x_center", "y_center"):
            assert not torch.isfinite(grads[name]).all(), f"expected non-finite grad for {name}"
        if n == 4.0:  # d(R/R_sersic)^(1/n)/dR_sersic ~ 0^(1/n - 1) = inf for n > 1
            assert not torch.isfinite(grads["R_sersic"]).all()

    def test_original_sersic_is_fine_away_from_origin(self):
        _, grads = eval_with_grads(original_sersic, 4.0, torch.float32, include_origin=False)
        assert all(torch.isfinite(g).all() for g in grads.values())

    @pytest.mark.parametrize("make", [torch.zeros, lambda *s: torch.full(s, 0.7)])
    def test_original_minmax_is_nan_on_constant_rows(self, make):
        t = make(2, 5).requires_grad_(True)
        out = original_minmax(t)
        assert torch.isnan(out).all()  # 0 / 0
        out.sum().backward()
        assert not torch.isfinite(t.grad).all()

    def test_unpromoted_float16_eps_underflows_at_origin(self):
        # 1e-24 underflows to 0.0 in float16, so unpromoted stabilization still yields NaN at R = 0
        def unpromoted_sersic(x, y, x_center, y_center, R_sersic, amp, n_sersic):
            b_n = 1.999 * n_sersic - 0.327
            eps = 1e-24
            R = torch.sqrt(torch.pow(x - x_center, 2) + torch.pow(y - y_center, 2) + eps)
            return amp * torch.pow(torch.e, -b_n * (torch.pow(R / R_sersic, 1 / n_sersic) - 1))

        _, grads = eval_with_grads(
            unpromoted_sersic, 4.0, torch.float16, include_origin=True, points=[CENTER]
        )
        for name in ("x", "y", "R_sersic"):
            assert torch.isnan(grads[name]).any(), f"expected NaN grad for {name} in unpromoted float16"


# --------------------------------------------------------------------------------------
# fix 1: sersic_law
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("family", FAMILIES)
class TestSersicLaw:
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("n", N_VALUES)
    def test_gradients_finite_at_origin_and_elsewhere(self, family, n, dtype):
        intensity, grads = eval_with_grads(patched_sersic(family), n, dtype, include_origin=True)
        assert torch.isfinite(intensity).all()
        for name in GRAD_NAMES:
            assert grads[name] is not None, f"no gradient reached {name}"
            assert torch.isfinite(grads[name]).all(), f"non-finite gradient for {name} (n={n}, {dtype})"

    @pytest.mark.parametrize("dtype,rtol", [(torch.float64, 1e-12), (torch.float32, 1e-6), (torch.float16, 1e-3)])
    @pytest.mark.parametrize("n", N_VALUES)
    def test_origin_value_matches_exact_analytic_centre(self, family, n, dtype, rtol):
        # exact centre: I(0) = amp * exp(b_n), preserved without radial epsilon distortion
        intensity, _ = eval_with_grads(
            patched_sersic(family), n, dtype, include_origin=True, points=[CENTER]
        )
        ref_dtype = torch.promote_types(dtype, torch.float32)
        b_n = 1.999 * torch.tensor(n, dtype=dtype).to(ref_dtype) - 0.327
        amp_val = torch.tensor(1.3, dtype=dtype).to(ref_dtype)
        expected = (amp_val * torch.exp(b_n)).to(dtype).to(ref_dtype)
        torch.testing.assert_close(intensity[0, 0].to(ref_dtype), expected, rtol=rtol, atol=0)

    @pytest.mark.parametrize("dtype,rtol", [(torch.float64, 1e-12), (torch.float32, 1e-6), (torch.float16, 1e-3)])
    @pytest.mark.parametrize("n", N_VALUES)
    def test_origin_gradients_exact_and_finite(self, family, n, dtype, rtol):
        _, grads = eval_with_grads(
            patched_sersic(family), n, dtype, include_origin=True, points=[CENTER]
        )
        for zero_name in ("x", "y", "x_center", "y_center", "R_sersic"):
            assert torch.isfinite(grads[zero_name]).all()
            assert (grads[zero_name] == 0).all(), f"expected exact 0.0 grad for {zero_name} at origin"

        ref_dtype = torch.promote_types(dtype, torch.float32)
        n_f = torch.tensor(n, dtype=dtype).to(ref_dtype)
        amp_f = torch.tensor(1.3, dtype=dtype).to(ref_dtype)
        b_n = 1.999 * n_f - 0.327
        expected_amp_grad = torch.exp(b_n)
        expected_n_grad = 1.999 * amp_f * expected_amp_grad
        torch.testing.assert_close(grads["amp"].to(ref_dtype), expected_amp_grad, rtol=rtol, atol=0)
        torch.testing.assert_close(grads["n_sersic"].to(ref_dtype), expected_n_grad, rtol=rtol, atol=0)

    @pytest.mark.parametrize("dtype,rtol", [(torch.float32, 1e-6), (torch.float64, 1e-12)])
    @pytest.mark.parametrize("n", N_VALUES)
    def test_forward_matches_exact_formula_for_positive_R(self, family, n, dtype, rtol):
        patched, _ = eval_with_grads(patched_sersic(family), n, dtype, include_origin=False)
        exact, _ = eval_with_grads(original_sersic, n, dtype, include_origin=False)
        torch.testing.assert_close(patched, exact, rtol=rtol, atol=0)

    @pytest.mark.parametrize("n", N_VALUES)
    def test_gradients_match_exact_formula_for_positive_R(self, family, n):
        _, patched = eval_with_grads(patched_sersic(family), n, torch.float64, include_origin=False)
        _, exact = eval_with_grads(original_sersic, n, torch.float64, include_origin=False)
        for name in GRAD_NAMES:
            torch.testing.assert_close(patched[name], exact[name], rtol=1e-9, atol=0)

    @pytest.mark.parametrize("n", N_VALUES)
    def test_zero_half_light_radius_stays_finite(self, family, n):
        # R_sersic == 0 would make R / R_sersic a division by zero
        intensity, grads = eval_with_grads(
            patched_sersic(family), n, torch.float32, include_origin=True, R_sersic=0.0
        )
        assert torch.isfinite(intensity).all()
        for name in GRAD_NAMES:
            assert torch.isfinite(grads[name]).all(), f"non-finite gradient for {name} with R_sersic=0"

    def test_python_float_half_light_radius_still_works(self, family):
        # sersic_args may hold plain floats and R_sersic=None falls back to them
        profiler = make_profiler(family, sersic_args=(1.0, 4.0, 0.25))
        x = torch.tensor([[0.3, 0.5]])
        y = torch.tensor([[-0.2, -0.1]])
        center = torch.tensor([[0.3]]), torch.tensor([[-0.2]])
        from_args = profiler.sersic_law(x, y, *center, None)
        explicit = profiler.sersic_law(x, y, *center, 0.25)
        torch.testing.assert_close(from_args, explicit)
        assert torch.isfinite(from_args).all()

    @pytest.mark.parametrize("dtype", HALF_DTYPES)
    @pytest.mark.parametrize("n", N_VALUES)
    def test_half_precision_center_gradients_are_finite(self, family, n, dtype):
        intensity, grads = eval_with_grads(
            patched_sersic(family), n, dtype, include_origin=True, points=[CENTER]
        )
        assert intensity.dtype == dtype
        assert torch.isfinite(intensity).all()
        for name in GRAD_NAMES:
            assert grads[name] is not None, f"no gradient reached {name}"
            assert torch.isfinite(grads[name]).all(), f"non-finite gradient for {name} (n={n}, {dtype})"

    @pytest.mark.parametrize("dtype,rtol", [(torch.float16, 2e-3), (torch.bfloat16, 1e-2)])
    @pytest.mark.parametrize("n", N_VALUES)
    def test_half_precision_with_off_center_points_finite_and_accurate(self, family, n, dtype, rtol):
        # Use amp=1.0 so analytical dI/dx at R=0.002 (~6.2e4) stays within float16 finite range (<=65504)
        intensity, grads = eval_with_grads(
            patched_sersic(family), n, dtype, include_origin=True, amp=1.0
        )
        assert intensity.dtype == dtype
        assert torch.isfinite(intensity).all()
        for name in GRAD_NAMES:
            assert torch.isfinite(grads[name]).all(), f"non-finite gradient for {name} (n={n}, {dtype})"

        # Compare against exact float32 evaluation of the same half-precision-quantized inputs
        # (atol=1e-7 covers Gaussian tail values below float16 min subnormal ~5.96e-8)
        off_pts = POINTS_OFF_CENTER
        ref = original_sersic(
            torch.tensor([[p[0] for p in off_pts]], dtype=dtype).float(),
            torch.tensor([[p[1] for p in off_pts]], dtype=dtype).float(),
            torch.tensor([[CENTER[0]]], dtype=dtype).float(),
            torch.tensor([[CENTER[1]]], dtype=dtype).float(),
            torch.tensor(0.25, dtype=dtype).float(),
            torch.tensor(1.0, dtype=dtype).float(),
            torch.tensor(n, dtype=dtype).float(),
        )
        torch.testing.assert_close(intensity[:, 1:].float(), ref, rtol=rtol, atol=1e-7)

    @pytest.mark.parametrize("dtype", HALF_DTYPES)
    @pytest.mark.parametrize("n", N_VALUES)
    def test_half_precision_zero_half_light_radius_stays_finite(self, family, n, dtype):
        intensity, grads = eval_with_grads(
            patched_sersic(family), n, dtype, include_origin=True, R_sersic=0.0, points=[CENTER]
        )
        assert intensity.dtype == dtype
        assert torch.isfinite(intensity).all()
        for name in GRAD_NAMES:
            assert torch.isfinite(grads[name]).all(), f"non-finite gradient for {name} with R_sersic=0 ({dtype})"

    @pytest.mark.parametrize("dtype", HALF_DTYPES)
    def test_mixed_precision_float32_coords_and_half_R_sersic_stays_finite(self, family, dtype):
        x = torch.tensor([[CENTER[0], 0.55]], dtype=torch.float32, requires_grad=True)
        y = torch.tensor([[CENTER[1], -0.2]], dtype=torch.float32, requires_grad=True)
        xc = torch.tensor([[CENTER[0]]], dtype=torch.float32, requires_grad=True)
        yc = torch.tensor([[CENTER[1]]], dtype=torch.float32, requires_grad=True)
        R_sersic = torch.tensor(0.0, dtype=dtype, requires_grad=True)
        profiler = make_profiler(family, sersic_args=[1.0, 4.0, 0.25])
        intensity = profiler.sersic_law(x, y, xc, yc, R_sersic)
        assert intensity.dtype == torch.float32
        assert torch.isfinite(intensity).all()
        intensity.sum().backward()
        for t in (x, y, xc, yc, R_sersic):
            assert torch.isfinite(t.grad).all()


# --------------------------------------------------------------------------------------
# fix 2: min-max scaling in create_lensing / create_sersic
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("family", FAMILIES)
class TestCreateLensing:
    def test_normal_batch_is_unchanged_in_character(self, family):
        outs, grad = run_create_lensing(family, blob_batch(), deflection(family))
        assert_all_finite(outs, "normal batch")
        assert torch.isfinite(grad).all()
        for i, o in enumerate(outs):
            flat = o.detach().flatten(1)
            # clamp is inactive for non-constant rows, so scaling is exactly [0, 1]
            assert (flat.amin(1) == 0).all(), f"output {i} min != 0"
            assert (flat.amax(1) == 1).all(), f"output {i} max != 1"

    def test_all_zero_batch(self, family):
        LR = torch.zeros(3, 1, 16, 16)
        outs, grad = run_create_lensing(family, LR, deflection(family))
        assert_all_finite(outs, "all-zero batch")
        assert torch.isfinite(grad).all()
        assert (outs[0] == 0).all()  # regenerated source of an empty image is exactly 0

    def test_constant_batch(self, family):
        LR = torch.full((3, 1, 16, 16), 0.5)
        outs, grad = run_create_lensing(family, LR, deflection(family))
        assert_all_finite(outs, "constant batch")
        assert torch.isfinite(grad).all()
        for o in outs:
            assert (o >= 0).all() and (o <= 1).all()

    def test_constant_batch_with_zero_deflection(self, family):
        # alpha == 0 samples the image on its own pixel grid -> a truly constant source
        LR = torch.full((2, 1, 16, 16), 0.5)
        alpha = torch.zeros_like(deflection(family, batch=2))
        outs, grad = run_create_lensing(family, LR, alpha)
        assert_all_finite(outs, "constant batch, alpha=0")
        assert torch.isfinite(grad).all()

    def test_mixed_batch_rows_are_independent(self, family):
        LR, alpha = blob_batch(), deflection(family)
        mixed_LR = LR.clone()
        mixed_LR[0] = 0.0  # constant row next to normal rows
        mixed, grad = run_create_lensing(family, mixed_LR, alpha)
        assert_all_finite(mixed, "mixed batch")
        assert torch.isfinite(grad).all()
        single, _ = run_create_lensing(family, LR[1:2], alpha[1:2])
        for m, s in zip(mixed, single):
            torch.testing.assert_close(m[1:2].detach(), s.detach(), rtol=1e-5, atol=1e-6)

    def test_zero_amplitude_sersic_gives_constant_rows(self, family):
        # amp = 0 -> every Sersic-derived image is identically 0 (max == min)
        outs, grad = run_create_lensing(
            family, blob_batch(), deflection(family), sersic_args=(0.0, 1.0, 0.25)
        )
        assert_all_finite(outs, "amp=0")
        assert torch.isfinite(grad).all()

    def test_create_lensing_matches_unperturbed_forward_formula(self, family):
        # Construct an LR peak at pixel (8, 8) -> (x_center_LR, y_center_LR) == (0, 0), and set
        # alpha_r[8, 8] = theta_r[8, 8] so pixel (8, 8) lands on R == 0 (where I is maximal).
        # With n=4.0, any center-value distortion shifts min-max normalization on all 255 non-center pixels.
        size = 16
        res = 0.05
        bound = res * size / 2
        pos = torch.linspace(-bound, bound, size)
        ty, tx = torch.meshgrid(pos, pos)
        tr = torch.sqrt(tx**2 + ty**2)
        ii, jj = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
        center_LR = torch.exp(-((ii - 8.0) ** 2 + (jj - 8.0) ** 2) / 4.0).unsqueeze(0).unsqueeze(0).float()
        center_alpha = torch.zeros(1, 1 if family == "DC" else 2, size, size)
        center_alpha[0, 0, 8, 8] = tr[8, 8]

        for LR, alpha in [
            (blob_batch(), deflection(family)),
            (center_LR, center_alpha),
        ]:
            outs, grad = run_create_lensing(family, LR, alpha, sersic_args=(1.0, 4.0, 0.25))
            assert_all_finite(outs, "create_lensing forward parity")
            assert torch.isfinite(grad).all()

            ref_prof = make_profiler(family, sersic_args=(1.0, 4.0, 0.25))
            amp, n_sersic, default_rs = ref_prof.sersic_args
            ref_prof.sersic_law = lambda x, y, xc, yc, Rs: original_sersic(
                x, y, xc, yc, default_rs if Rs is None else Rs, amp, n_sersic
            )
            with torch.no_grad():
                ref_outs = ref_prof.create_lensing(LR, alpha, alpha, ref_prof.resolution, ref_prof.resolution, 1)

            for o, r in zip(outs, ref_outs):
                torch.testing.assert_close(o.detach(), r, rtol=1e-6, atol=1e-6)


# create_sersic is unused by the training code. In GAN and fGAN it crashes before reaching the
# min-max scaling because it calls .view() on a non-contiguous meshgrid (the other four families
# use .reshape()). That is a separate pre-existing bug, deliberately not changed by the #255 fix.
CREATE_SERSIC_FAMILIES = [
    pytest.param(
        family,
        marks=pytest.mark.xfail(
            raises=RuntimeError,
            reason="pre-existing, unrelated to #255: create_sersic uses .view() on a non-contiguous tensor",
        ),
    )
    if family in ("GAN", "fGAN")
    else family
    for family in FAMILIES
]


@pytest.mark.parametrize("family", CREATE_SERSIC_FAMILIES)
class TestCreateSersic:
    def test_constant_profile(self, family):
        profiler = make_profiler(family, sersic_args=(0.0, 1.0, 0.25))
        S_lens = profiler.create_sersic(blob_batch(), profiler.resolution, None)
        assert torch.isfinite(S_lens).all()
        assert (S_lens == 0).all()

    def test_normal_profile(self, family):
        profiler = make_profiler(family)
        S_lens = profiler.create_sersic(blob_batch(), profiler.resolution, None)
        assert torch.isfinite(S_lens).all()
        assert (S_lens.amin(1) == 0).all() and (S_lens.amax(1) == 1).all()
