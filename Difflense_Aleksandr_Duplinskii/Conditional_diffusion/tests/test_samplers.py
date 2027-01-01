from pathlib import Path
import sys

import pytest
import torch
import torch.nn as nn

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import samplers  # noqa: E402


class AnalyticalLinearFlowModel(nn.Module):
    """Exact linear-interpolation flow field v(x_t, t) = (x_t - x_cond) / t.

    Under x_t = (1 - t) * x_0 + t * x_1 with target x_0 = x_cond, integrating
    dx/dt = v from t = 1 down to t -> 0 recovers x_cond. Any reversal of the
    time schedule evaluates near t = 0 on pure noise and diverges.
    """

    def __init__(self, embed_dim: int = samplers.EMBED_DIM) -> None:
        super().__init__()
        self.half_dim = embed_dim // 2
        self.dummy = nn.Parameter(torch.zeros(1))
        self.recorded_times: list[float] = []
        self.seen_training_flags: list[bool] = []

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor, x_cond: torch.Tensor) -> torch.Tensor:
        self.seen_training_flags.append(self.training)
        t = torch.atan2(t_emb[:, 0], t_emb[:, self.half_dim]).view(-1, 1, 1, 1)
        self.recorded_times.append(float(t[0].item()))
        return (x - x_cond) / t.clamp_min(1e-4)


class TimeDependentQuadraticFlowModel(nn.Module):
    """Velocity field v(t) = 2 * t * (0 - x_cond) for x(t) = x_cond - t^2 * x_cond.

    Integrating from t = 1 (starting from x = 0) to t = 0 yields x(0) = x_cond.
    """

    def __init__(self, embed_dim: int = samplers.EMBED_DIM) -> None:
        super().__init__()
        self.half_dim = embed_dim // 2
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor, x_cond: torch.Tensor) -> torch.Tensor:
        t = torch.atan2(t_emb[:, 0], t_emb[:, self.half_dim]).view(-1, 1, 1, 1)
        return -2.0 * t * x_cond


class RecordingDiffusionModel(nn.Module):
    """Minimal conditional/unconditional stub recording train/eval mode and shapes."""

    def __init__(self, expect_flag: bool = False) -> None:
        super().__init__()
        self.expect_flag = expect_flag
        self.proj = nn.Conv2d(1, 1, kernel_size=1)
        self.drop = nn.Dropout(p=0.5)
        self.seen_training_flags: list[bool] = []

    def forward(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor,
        x_cond: torch.Tensor | None = None,
        cond_flag: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.seen_training_flags.append(self.training)
        out = self.drop(self.proj(x))
        if x_cond is not None:
            out = out + 0.0 * x_cond
        if self.expect_flag:
            assert cond_flag is not None
            out = out + 0.0 * cond_flag.view(-1, 1, 1, 1)
        return out + 0.0 * t_emb.sum()


@pytest.mark.parametrize("solver", ["euler", "heun"])
def test_flow_conditional_integrates_from_t1_to_t0_and_converges(solver: str):
    torch.manual_seed(0)
    model = AnalyticalLinearFlowModel()
    x_cond = torch.linspace(-0.8, 0.8, 2 * 1 * 8 * 8).reshape(2, 1, 8, 8)

    out = samplers.sample_flow_conditional(
        model, x_cond, steps=30, solver=solver, return_range="minus1_1"
    )

    # Time schedule must walk strictly downward from t=1.0 toward ~0.0.
    assert model.recorded_times[0] == pytest.approx(1.0, abs=1e-5)
    assert model.recorded_times[-1] < 0.06
    assert all(a >= b for a, b in zip(model.recorded_times, model.recorded_times[1:]))

    # Analytical trajectory should recover the target x_cond accurately.
    assert torch.allclose(out, x_cond, atol=2e-2)


def test_flow_conditional_return_range_and_heun_accuracy(monkeypatch):
    torch.manual_seed(1)
    model = TimeDependentQuadraticFlowModel()
    x_cond = torch.full((2, 1, 4, 4), 0.6)

    # Force initial state x(1) = 0 so x(t) = x_cond * (1 - t^2) integrates to x_cond.
    monkeypatch.setattr(torch, "randn_like", lambda tensor, **_: torch.zeros_like(tensor))

    out_euler = samplers.sample_flow_conditional(
        model, x_cond, steps=10, solver="euler", return_range="minus1_1"
    )
    out_heun = samplers.sample_flow_conditional(
        model, x_cond, steps=10, solver="heun", return_range="minus1_1"
    )
    out_01 = samplers.sample_flow_conditional(
        model, x_cond, steps=10, solver="heun", return_range="0_1"
    )

    err_euler = (out_euler - x_cond).abs().max().item()
    err_heun = (out_heun - x_cond).abs().max().item()
    assert err_heun < err_euler
    assert err_heun < 1e-2
    assert torch.allclose(out_01, (x_cond + 1.0) / 2.0, atol=1e-2)


def test_samplers_switch_to_eval_and_restore_training_mode(monkeypatch):
    monkeypatch.setattr(samplers, "T", 3)
    monkeypatch.setattr(samplers, "IMG_SIZE", 8)

    x_cond = torch.zeros(2, 1, 8, 8)

    for sampler_fn, args, kwargs, expect_flag in [
        (samplers.sample_epsilon, (), {}, False),
        (samplers.sample_v, (), {}, False),
        (samplers.sample_epsilon_conditional, (x_cond,), {"T": 3}, False),
        (samplers.sample_v_conditional, (x_cond,), {"T": 3}, False),
        (samplers.sample_v_conditional_cfg, (x_cond,), {"T": 3, "timesteps": [2, 0]}, False),
        (samplers.sample_epsilon_conditional_cfg, (x_cond,), {"T": 3, "timesteps": [2, 0]}, True),
        (samplers.sample_flow_conditional, (x_cond,), {"steps": 3, "solver": "heun"}, False),
    ]:
        model = RecordingDiffusionModel(expect_flag=expect_flag)
        model.train()
        out = sampler_fn(model, *args, **kwargs)
        assert out.shape == (2, 1, 8, 8) or out.shape == (1, 1, 8, 8)
        assert model.seen_training_flags and all(flag is False for flag in model.seen_training_flags)
        assert model.training is True

        model.eval()
        model.seen_training_flags.clear()
        sampler_fn(model, *args, **kwargs)
        assert all(flag is False for flag in model.seen_training_flags)
        assert model.training is False


def test_timestep_embedding_matches_input_device():
    timesteps = torch.tensor([0, 5, 10], dtype=torch.long, device="cpu")
    emb = samplers.get_timestep_embedding(timesteps, samplers.EMBED_DIM)
    assert emb.device == timesteps.device
    assert emb.shape == (3, samplers.EMBED_DIM)
    assert torch.isfinite(emb).all()


@pytest.mark.parametrize(
    "fn,kwargs",
    [
        (samplers.sample_flow_conditional, {"steps": 0}),
        (samplers.sample_flow_conditional, {"steps": 4, "solver": "rk4"}),
        (samplers.sample_flow_conditional, {"steps": 4, "return_range": "invalid"}),
        (samplers.sample_v_conditional, {"T": 0}),
        (samplers.sample_v_conditional, {"T": 1001}),
        (samplers.sample_v_conditional_cfg, {"T": 5, "timesteps": []}),
        (samplers.sample_epsilon_conditional_cfg, {"T": 5, "timesteps": [1000]}),
        (samplers.sample_epsilon_conditional_cfg, {"T": 5, "timesteps": [-1]}),
    ],
)
def test_invalid_inputs_raise_and_preserve_training_mode(fn, kwargs):
    model = RecordingDiffusionModel()
    model.train()
    x_cond = torch.zeros(2, 1, 8, 8)
    with pytest.raises(ValueError):
        fn(model, x_cond, **kwargs)
    assert model.training is True


def test_non_4d_or_empty_x_cond_rejected():
    model = RecordingDiffusionModel()
    with pytest.raises(ValueError):
        samplers.sample_flow_conditional(model, torch.zeros(1, 8, 8), steps=2)
    with pytest.raises(ValueError):
        samplers.sample_epsilon_conditional(model, torch.zeros(0, 1, 8, 8), T=2)
    with pytest.raises(ValueError):
        samplers.sample_epsilon(model, n_samples=0)
