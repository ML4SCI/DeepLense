from contextlib import contextmanager
import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

try:
    from models import get_time_embedding_continuous
except (ImportError, NameError):
    def get_time_embedding_continuous(t: torch.Tensor, dim: int) -> torch.Tensor:
        """Continuous sinusoidal time embedding for flow matching."""
        half_dim = dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(0, half_dim, dtype=torch.float32, device=t.device) / half_dim
        )
        angles = t[:, None] * freqs[None, :]
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

# --- Hyperparameters ---
T = 1000
BATCH_SIZE = 256
IMG_SIZE = 64
EMBED_DIM = 128
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


@contextmanager
def _eval_mode(model: nn.Module):
    """Temporarily switch model to eval mode and restore original training state."""
    was_training = model.training
    model.eval()
    try:
        yield
    finally:
        if was_training:
            model.train()


def _model_device(model: nn.Module) -> torch.device:
    """Infer the target device from model parameters or buffers, falling back to DEVICE."""
    for tensor in model.parameters():
        return tensor.device
    for tensor in model.buffers():
        return tensor.device
    return torch.device(DEVICE)


def _schedule_tensors(device: torch.device, num_steps: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Validate step count against the precomputed schedule and move slices to ``device``."""
    if num_steps <= 0 or num_steps > len(betas):
        raise ValueError(f"T must be in [1, {len(betas)}], got {num_steps}")
    return betas.to(device), alphas.to(device), alphas_cumprod.to(device)


def cosine_beta_schedule(timesteps, s=0.008):
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * np.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    alphas_cumprod = torch.clip(alphas_cumprod, 1e-8, 1.0)
    
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    betas = torch.clip(betas, 1e-5, 0.999)
    return betas


def cosine_beta_schedule_custom(timesteps, beta_start=1e-4, beta_end=0.02):
    """
    Returns a cosine-shaped beta schedule scaled to [beta_start, beta_end].

    Args:
        timesteps (int): Number of diffusion steps.
        beta_start (float): Minimum beta value.
        beta_end (float): Maximum beta value.

    Returns:
        torch.Tensor: Tensor of shape (timesteps,) with the beta schedule.
    """
    x = torch.linspace(0, 1, timesteps)
    cosine = (1 + torch.cos(np.pi * x + np.pi)) / 2
    cosine = (cosine - cosine.min()) / (cosine.max() - cosine.min())  # Normalize to [0, 1]
    betas = beta_start + cosine * (beta_end - beta_start)  # Scale to desired range
    return betas



# --- Noise Schedule ---
# betas = torch.linspace(1e-4, 0.02, T).to(DEVICE)
betas = cosine_beta_schedule_custom(T).to(DEVICE)
# betas = cosine_beta_schedule(T).to(DEVICE)
alphas = 1. - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)


# --- EMA Update ---
def update_ema(ema_model, model, decay):
    with torch.no_grad():
        for ema_param, param in zip(ema_model.parameters(), model.parameters()):
            ema_param.data.mul_(decay).add_(param.data, alpha=1 - decay)
            
# --- Timestep Embedding ---
def get_timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    half_dim = dim // 2
    freqs = torch.exp(
        -math.log(10000) * torch.arange(0, half_dim, dtype=torch.float32, device=timesteps.device) / half_dim
    )
    angles = timesteps[:, None].float() * freqs[None, :]
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

# --- Forward Diffusion ---
def q_sample(x0, t, noise):
    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod[t]).view(-1, 1, 1, 1).to(DEVICE)
    sqrt_one_minus = torch.sqrt(1 - alphas_cumprod[t]).view(-1, 1, 1, 1).to(DEVICE)
    return sqrt_alphas_cumprod * x0 + sqrt_one_minus * noise

# --- Ensure shapes match before adding ---

def center_crop(tensor, target_height, target_width):
    _, _, h, w = tensor.shape
    start_h = (h - target_height) // 2
    start_w = (w - target_width) // 2
    return tensor[:, :, start_h:start_h + target_height, start_w:start_w + target_width]


def predict_x0_from_noise(x_t, t, pred_noise, alphas_cumprod):
    sqrt_alpha_bar_t = alphas_cumprod[t].sqrt().view(-1, 1, 1, 1)
    sqrt_one_minus_alpha_bar_t = (1 - alphas_cumprod[t]).sqrt().view(-1, 1, 1, 1)
    x0_hat = (x_t - sqrt_one_minus_alpha_bar_t * pred_noise) / sqrt_alpha_bar_t
    return x0_hat.clamp(-1, 1)  # Optional clamp to valid range


def sample_epsilon(model: nn.Module, n_samples: int = 1) -> torch.Tensor:
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}")
    device = _model_device(model)
    betas_dev, alphas_dev, alphas_cumprod_dev = _schedule_tensors(device, T)
    x = torch.randn(n_samples, 1, IMG_SIZE, IMG_SIZE, device=device)  # Start with x_T

    with _eval_mode(model), torch.no_grad():
        for t in reversed(range(T)):
            t_batch = torch.full((n_samples,), t, device=device, dtype=torch.long)
            t_emb = get_timestep_embedding(t_batch, EMBED_DIM)

            eps_theta = model(x, t_emb)

            alpha_t = alphas_dev[t_batch].view(-1, 1, 1, 1)
            alpha_bar_t = alphas_cumprod_dev[t_batch].view(-1, 1, 1, 1)
            beta_t = betas_dev[t_batch].view(-1, 1, 1, 1)

            assert eps_theta.shape == x.shape, "Prediction shape mismatch"
            assert alpha_t.shape == x.shape[:1] + (1, 1, 1), "alpha_t shape mismatch"
            assert not torch.isnan(eps_theta).any(), "NaNs in prediction"
            assert not torch.isinf(eps_theta).any(), "Infs in prediction"

            mu = (1.0 / torch.sqrt(alpha_t)) * (
                x - ((1 - alpha_t) / torch.sqrt(1 - alpha_bar_t)) * eps_theta
            )

            noise = torch.randn_like(x) if t > 0 else torch.zeros_like(x)
            x = mu + torch.sqrt(beta_t) * noise
    return (x + 1) / 2


def sample_epsilon_conditional(model: nn.Module, x_cond: torch.Tensor, T: int = T) -> torch.Tensor:
    """
    Conditional sampling from diffusion model.

    Args:
        model: trained conditional diffusion model
        x_cond: conditioning image [B, 1, H, W] (e.g. blurred low-res image)
        T: number of diffusion steps

    Returns:
        Generated high-resolution image [B, 1, H, W] in [0, 1] range
    """
    if x_cond.ndim != 4 or x_cond.size(0) == 0:
        raise ValueError(f"x_cond must be a non-empty 4D tensor [B, C, H, W], got {tuple(x_cond.shape)}")
    device = x_cond.device
    betas_dev, alphas_dev, alphas_cumprod_dev = _schedule_tensors(device, T)
    n_samples = x_cond.size(0)
    x = torch.randn_like(x_cond)  # Start from noise, same shape as condition

    with _eval_mode(model), torch.no_grad():
        for t in reversed(range(T)):
            t_batch = torch.full((n_samples,), t, device=device, dtype=torch.long)
            t_emb = get_timestep_embedding(t_batch, EMBED_DIM)

            eps_theta = model(x, t_emb, x_cond)

            alpha_t = alphas_dev[t_batch].view(-1, 1, 1, 1)
            alpha_bar_t = alphas_cumprod_dev[t_batch].view(-1, 1, 1, 1)
            beta_t = betas_dev[t_batch].view(-1, 1, 1, 1)

            mu = (1.0 / torch.sqrt(alpha_t)) * (
                x - ((1 - alpha_t) / torch.sqrt(1 - alpha_bar_t)) * eps_theta
            )

            noise = torch.randn_like(x) if t > 0 else torch.zeros_like(x)
            x = mu + torch.sqrt(beta_t) * noise

    return (x + 1) / 2  # Return in [0, 1] range


def sample_v(model: nn.Module, n_samples: int = 1) -> torch.Tensor:
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}")
    device = _model_device(model)
    betas_dev, alphas_dev, alphas_cumprod_dev = _schedule_tensors(device, T)

    with _eval_mode(model), torch.no_grad():
        x = torch.randn(n_samples, 1, IMG_SIZE, IMG_SIZE, device=device)  # x_T

        for t in reversed(range(T)):
            t_batch = torch.full((n_samples,), t, device=device, dtype=torch.long)
            t_emb = get_timestep_embedding(t_batch, EMBED_DIM)

            v_pred = model(x, t_emb)

            alpha_bar_t = alphas_cumprod_dev[t_batch].view(-1, 1, 1, 1)
            sqrt_ab = torch.sqrt(alpha_bar_t)
            sigma_t = torch.sqrt(1. - alpha_bar_t)

            eps_theta = sqrt_ab * v_pred + sigma_t * x

            alpha_t = alphas_dev[t_batch].view(-1, 1, 1, 1)
            beta_t = betas_dev[t_batch].view(-1, 1, 1, 1)

            mu = (1 / torch.sqrt(alpha_t)) * (x - (1 - alpha_t) / sigma_t * eps_theta)
            noise = torch.randn_like(x) if t > 0 else torch.zeros_like(x)
            x = mu + torch.sqrt(beta_t) * noise

        x = torch.clamp(x, -1., 1.)
        return (x + 1) / 2


@torch.no_grad()
def sample_v_conditional(model: nn.Module, x_cond: torch.Tensor, T: int = T) -> torch.Tensor:
    """
    Conditional sampling with v-parameterization.

    Args:
        model: trained conditional diffusion model that outputs v_pred
               signature: model(x_t, t_emb, x_cond) -> v_pred
        x_cond: conditioning image [B, 1, H, W] (e.g., LR/blurred)
        T: number of diffusion steps

    Returns:
        Generated high-resolution image [B, 1, H, W] in [0, 1].
    """
    if x_cond.ndim != 4 or x_cond.size(0) == 0:
        raise ValueError(f"x_cond must be a non-empty 4D tensor [B, C, H, W], got {tuple(x_cond.shape)}")
    device = x_cond.device
    betas_dev, alphas_dev, alphas_cumprod_dev = _schedule_tensors(device, T)
    B = x_cond.size(0)
    x = torch.randn_like(x_cond, device=device)  # x_T

    with _eval_mode(model):
        for t in reversed(range(T)):
            t_batch = torch.full((B,), t, device=device, dtype=torch.long)
            t_emb = get_timestep_embedding(t_batch, EMBED_DIM)

            v_pred = model(x, t_emb, x_cond)

            alpha_bar_t = alphas_cumprod_dev[t_batch].view(B, 1, 1, 1)
            sqrt_ab = torch.sqrt(alpha_bar_t)
            sigma_t = torch.sqrt(1.0 - alpha_bar_t)
            eps_hat = sqrt_ab * v_pred + sigma_t * x

            alpha_t = alphas_dev[t_batch].view(B, 1, 1, 1)
            beta_t = betas_dev[t_batch].view(B, 1, 1, 1)

            mu = (1.0 / torch.sqrt(alpha_t)) * (x - ((1.0 - alpha_t) / sigma_t) * eps_hat)

            noise = torch.randn_like(x) if t > 0 else torch.zeros_like(x)
            x = mu + torch.sqrt(beta_t) * noise

    x = torch.clamp(x, -1.0, 1.0)
    return (x + 1.0) / 2.0


@torch.no_grad()
def sample_v_conditional_cfg(
    model: nn.Module,
    x_cond: torch.Tensor,
    T: int = T,
    guidance_scale: float = 2.0,
    timesteps=None,
) -> torch.Tensor:
    """
    v-parameterized conditional sampling with classifier-free guidance.
    model: predicts v; signature model(x_t, t_emb, x_cond)
    x_cond: [B,1,H,W] in [-1,1]
    guidance_scale: s; 1.0 = no guidance; 2-3 gives stronger adherence to condition
    timesteps: optional list/1D tensor of descending ints; default uses all 0..T-1
    """
    if x_cond.ndim != 4 or x_cond.size(0) == 0:
        raise ValueError(f"x_cond must be a non-empty 4D tensor [B, C, H, W], got {tuple(x_cond.shape)}")
    device = x_cond.device
    betas_dev, alphas_dev, alphas_cumprod_dev = _schedule_tensors(device, T)
    B = x_cond.size(0)
    x = torch.randn_like(x_cond)

    if timesteps is None:
        t_schedule = torch.arange(T - 1, -1, -1, device=device)
    else:
        t_schedule = torch.as_tensor(timesteps, device=device).long()
        if t_schedule.numel() == 0 or (t_schedule < 0).any() or (t_schedule >= len(betas_dev)).any():
            raise ValueError(f"timesteps must be non-empty with values in [0, {len(betas_dev) - 1}]")

    zeros_cond = torch.zeros_like(x_cond)

    with _eval_mode(model):
        for t in t_schedule:
            t_val = int(t.item())
            t_batch = torch.full((B,), t_val, device=device, dtype=torch.long)
            t_emb = get_timestep_embedding(t_batch, EMBED_DIM)

            v_uncond = model(x, t_emb, zeros_cond)
            v_cond = model(x, t_emb, x_cond)
            v_guided = v_uncond + guidance_scale * (v_cond - v_uncond)

            alpha_bar_t = alphas_cumprod_dev[t_batch].view(B, 1, 1, 1)
            alpha_t = torch.sqrt(alpha_bar_t)
            sigma_t = torch.sqrt(1.0 - alpha_bar_t)
            eps_hat = alpha_t * v_guided + sigma_t * x

            alpha_t_scalar = alphas_dev[t_batch].view(B, 1, 1, 1)
            beta_t = betas_dev[t_batch].view(B, 1, 1, 1)
            mu = (1.0 / torch.sqrt(alpha_t_scalar)) * (x - ((1.0 - alpha_t_scalar) / sigma_t) * eps_hat)
            noise = torch.randn_like(x) if t_val > 0 else torch.zeros_like(x)
            x = mu + torch.sqrt(beta_t) * noise

    return (x.clamp(-1, 1) + 1) / 2  # [0,1]


@torch.no_grad()
def sample_epsilon_conditional_cfg(
    model: nn.Module,
    x_cond: torch.Tensor,
    T: int = T,
    guidance_scale: float = 2.5,
    timesteps=None,
    to_image: bool = True,
) -> torch.Tensor:
    """
    Classifier-free guidance sampler for ε-prediction models (DDPM update).

    model:  predicts epsilon; signature model(x_t, t_emb, x_cond, cond_flag)
    x_cond: [B,1,H,W] in [-1,1]
    T:      total diffusion steps (len of schedules)
    guidance_scale (s): 1.0 = no guidance; ~2–4 typical
    timesteps: optional 1D list/tensor of steps to run (DESCENDING). If None, uses T-1..0.
    to_image: if True, map from [-1,1] -> [0,1] at the end.

    Requires global (or outer-scope) 1D tensors on device:
      - betas            (len T)
      - alphas           (len T) where alphas = 1 - betas
      - alphas_cumprod   (len T) ᾱ_t = ∏_{i<=t} α_i
    """
    if x_cond.ndim != 4 or x_cond.size(0) == 0:
        raise ValueError(f"x_cond must be a non-empty 4D tensor [B, C, H, W], got {tuple(x_cond.shape)}")
    device = x_cond.device
    betas_dev, alphas_dev, alphas_cumprod_dev = _schedule_tensors(device, T)
    B = x_cond.size(0)
    x = torch.randn_like(x_cond)

    if timesteps is None:
        t_schedule = torch.arange(T - 1, -1, -1, device=device)
    else:
        t_schedule = torch.as_tensor(timesteps, device=device).long()
        if t_schedule.numel() == 0 or (t_schedule < 0).any() or (t_schedule >= len(betas_dev)).any():
            raise ValueError(f"timesteps must be non-empty with values in [0, {len(betas_dev) - 1}]")

    def gather(v: torch.Tensor, t_idx: torch.Tensor) -> torch.Tensor:
        return v[t_idx].view(B, 1, 1, 1)

    with _eval_mode(model):
        for t in t_schedule:
            t_val = int(t.item())
            t_batch = torch.full((B,), t_val, device=device, dtype=torch.long)
            t_emb = get_timestep_embedding(t_batch, EMBED_DIM)

            # ------- CFG: cond & uncond in ONE forward -------
            x_cat = torch.cat([x, x], dim=0)
            t_emb_cat = torch.cat([t_emb, t_emb], dim=0)
            xcond_cat = torch.cat([x_cond, x_cond], dim=0)
            flags_cat = torch.cat([
                torch.ones(B, 1, device=device),   # cond
                torch.zeros(B, 1, device=device),  # uncond
            ], dim=0)

            eps_cat = model(x_cat, t_emb_cat, xcond_cat, flags_cat)
            eps_cond, eps_uncond = eps_cat[:B], eps_cat[B:]
            eps_hat = eps_uncond + guidance_scale * (eps_cond - eps_uncond)

            # ------- DDPM update (use posterior variance \tilde{β}_t) -------
            alpha_t = gather(alphas_dev, t_batch)
            beta_t = gather(betas_dev, t_batch)
            alpha_bar_t = gather(alphas_cumprod_dev, t_batch)
            prev_t = torch.clamp(t_batch - 1, min=0)
            alpha_bar_tm1 = gather(alphas_cumprod_dev, prev_t)

            sqrt_one_m_ab = torch.sqrt(1.0 - alpha_bar_t)
            mu = (x - (beta_t / sqrt_one_m_ab) * eps_hat) / torch.sqrt(alpha_t)

            tilde_beta = (1.0 - alpha_bar_tm1) / (1.0 - alpha_bar_t) * beta_t

            noise = torch.randn_like(x) if t_val > 0 else torch.zeros_like(x)
            x = mu + torch.sqrt(tilde_beta) * noise

    if to_image:
        return (x.clamp(-1, 1) + 1) / 2.0
    return x


def cosine_timesteps(steps: int, device: torch.device, eps: float = 1e-3) -> torch.Tensor:
    if steps <= 0:
        raise ValueError(f"steps must be positive, got {steps}")
    s = torch.linspace(0, 1, steps + 1, device=device)
    return torch.cos((s * (1 - eps)) * (torch.pi / 2))  # 1 -> ~0


@torch.no_grad()
def sample_flow_conditional(
    model: nn.Module,
    x_cond: torch.Tensor,
    steps: int = 100,
    solver: str = "heun",       # "euler" or "heun"
    return_range: str = "0_1",  # "0_1" or "minus1_1"
) -> torch.Tensor:
    """
    Conditional sampling for a flow-matching model (linear path).

    Args:
        model: trained conditional flow model (could be ema_model)
        x_cond: conditioning tensor [B, C, H, W]
        steps: number of ODE steps between t=1 -> t=0
        solver: "euler" (explicit Euler) or "heun" (RK2 predictor-corrector)
        return_range: "0_1" to map from [-1,1] -> [0,1], or "minus1_1" to keep [-1,1]

    Returns:
        x: generated sample [B, C, H, W]
    """
    if x_cond.ndim != 4 or x_cond.size(0) == 0:
        raise ValueError(f"x_cond must be a non-empty 4D tensor [B, C, H, W], got {tuple(x_cond.shape)}")
    if steps <= 0:
        raise ValueError(f"steps must be positive, got {steps}")
    solver_name = solver.lower()
    if solver_name not in ("euler", "heun"):
        raise ValueError("solver must be 'euler' or 'heun'")
    if return_range not in ("0_1", "minus1_1"):
        raise ValueError("return_range must be '0_1' or 'minus1_1'")

    device = x_cond.device

    # Initial condition: prior at t=1 (standard normal)
    x = torch.randn_like(x_cond)

    # Cosine time grid monotonically decreasing from 1.0 -> ~0.0
    ts = cosine_timesteps(steps, device)

    with _eval_mode(model):
        for k in range(steps):
            t_curr = ts[k]
            t_next = ts[k + 1]
            dt = t_next - t_curr  # negative step size as t integrates 1 -> ~0

            # Embed continuous time
            t_batch = t_curr.expand(x.size(0))
            t_emb = get_time_embedding_continuous(t_batch, EMBED_DIM)

            v = model(x, t_emb, x_cond)  # predict velocity

            if solver_name == "euler":
                x = x + dt * v
            else:
                # Predictor
                x_pred = x + dt * v

                # Corrector: evaluate at (x_pred, t_next)
                t_batch_next = t_next.expand(x.size(0))
                t_emb_next = get_time_embedding_continuous(t_batch_next, EMBED_DIM)
                v_pred = model(x_pred, t_emb_next, x_cond)

                x = x + dt * 0.5 * (v + v_pred)

    if return_range == "0_1":
        return (x + 1) / 2
    return x


