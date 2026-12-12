import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

class EMA:
    def __init__(self, beta):
        super().__init__()
        self.beta = beta
        self.step = 0

    def update_model_average(self, ma_model, current_model):
        for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters()):
            old_weight, up_weight = ma_params.data, current_params.data
            ma_params.data = self.update_average(old_weight, up_weight)

    def update_average(self, old, new):
        if old is None:
            return new
        return old * self.beta + (1 - self.beta) * new

    def step_ema(self, ema_model, model, step_start_ema=2000):
        if self.step < step_start_ema:
            self.reset_parameters(ema_model, model)
            self.step += 1
            return
        self.update_model_average(ema_model, model)
        self.step += 1

    def reset_parameters(self, ema_model, model):
        ema_model.load_state_dict(model.state_dict())

class SelfAttention(nn.Module):
    def __init__(self, channels, size):
        super(SelfAttention, self).__init__()
        self.channels = channels
        self.size = size
        self.mha = nn.MultiheadAttention(channels, 4, batch_first=True)
        self.ln = nn.LayerNorm([channels])
        self.ff_self = nn.Sequential(
            nn.LayerNorm([channels]),
            nn.Linear(channels, channels),
            nn.GELU(),
            nn.Linear(channels, channels),
        )

    def forward(self, x):
        batch_size, channels, height, width = x.shape
        x = x.reshape(batch_size, channels, height * width).swapaxes(1, 2)
        x_ln = self.ln(x)
        attention_value, _ = self.mha(x_ln, x_ln, x_ln)
        attention_value = attention_value + x
        attention_value = self.ff_self(attention_value) + attention_value
        return attention_value.swapaxes(2, 1).reshape(batch_size, channels, height, width)

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None, residual=False):
        super().__init__()
        self.residual = residual
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(1, mid_channels),
            nn.GELU(),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(1, out_channels),
        )

    def forward(self, x):
        if self.residual:
            return F.gelu(x + self.double_conv(x))
        else:
            return self.double_conv(x)

class Down(nn.Module):
    def __init__(self, in_channels, out_channels, emb_dim=256):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, in_channels, residual=True),
            DoubleConv(in_channels, out_channels),
        )

        self.emb_layer = nn.Sequential(
            nn.SiLU(),
            nn.Linear(
                emb_dim,
                out_channels
            ),
        )

    def forward(self, x, t, cond):
        x = self.maxpool_conv(x)
        emb = self.emb_layer(t)[:, :, None, None].repeat(1, 1, x.shape[-2], x.shape[-1])
        cond = nn.functional.interpolate(cond, size=(x.shape[-2], x.shape[-1]), mode='bilinear', align_corners=True)
        return x + emb + cond

class Up(nn.Module):
    def __init__(self, in_channels, out_channels, emb_dim=256):
        super().__init__()

        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = nn.Sequential(
            DoubleConv(in_channels, in_channels, residual=True),
            DoubleConv(in_channels, out_channels, in_channels // 2),
        )

        self.emb_layer = nn.Sequential(
            nn.SiLU(),
            nn.Linear(
                emb_dim,
                out_channels
            ),
        )

    def forward(self, x, skip_x, t, cond):
        x = self.up(x)
        x = torch.cat([skip_x, x], dim=1)
        x = self.conv(x)
        emb = self.emb_layer(t)[:, :, None, None].repeat(1, 1, x.shape[-2], x.shape[-1])
        cond = nn.functional.interpolate(cond, size=(x.shape[-2], x.shape[-1]), mode='bilinear', align_corners=True)
        return x + emb + cond

class UNet(nn.Module):
    def __init__(self, c_in=1, c_out=1, time_dim=256, device="cuda"):
        super().__init__()
        self.device = device
        self.time_dim = time_dim
        self.inc = DoubleConv(c_in, 64)
        self.down1 = Down(64, 128)
        self.sa1 = SelfAttention(128, 32)
        self.down2 = Down(128, 256)
        self.sa2 = SelfAttention(256, 16)
        self.down3 = Down(256, 256)
        self.sa3 = SelfAttention(256, 8)

        self.bot1 = DoubleConv(256, 512)
        self.bot2 = DoubleConv(512, 512)
        self.bot3 = DoubleConv(512, 256)

        self.up1 = Up(512, 128)
        self.sa4 = SelfAttention(128, 16)
        self.up2 = Up(256, 64)
        self.sa5 = SelfAttention(64, 32)
        self.up3 = Up(128, 64)
        self.sa6 = SelfAttention(64, 64)
        self.outc = nn.Conv2d(64, c_out, kernel_size=1)

    def pos_encoding(self, t, channels):
        dtype = t.dtype if t.is_floating_point() else torch.float32
        inv_freq = 1.0 / (
            10000
            ** (torch.arange(0, channels, 2, device=t.device, dtype=dtype) / channels)
        )
        pos_enc_a = torch.sin(t.repeat(1, channels // 2) * inv_freq)
        pos_enc_b = torch.cos(t.repeat(1, channels // 2) * inv_freq)
        pos_enc = torch.cat([pos_enc_a, pos_enc_b], dim=-1)
        return pos_enc

    def forward(self, x, t, cond):
        t = t.unsqueeze(-1).to(device=x.device, dtype=x.dtype)
        t = self.pos_encoding(t, self.time_dim)

        x1 = self.inc(x)
        x2 = self.down1(x1, t, cond)
        x2 = self.sa1(x2)
        x3 = self.down2(x2, t, cond)
        x3 = self.sa2(x3)
        x4 = self.down3(x3, t, cond)
        x4 = self.sa3(x4)

        x4 = self.bot1(x4)
        x4 = self.bot2(x4)
        x4 = self.bot3(x4)

        x = self.up1(x4, x3, t, cond)
        x = self.sa4(x)
        x = self.up2(x, x2, t, cond)
        x = self.sa5(x)
        x = self.up3(x, x1, t, cond)
        x = self.sa6(x)
        output = self.outc(x)
        return output
    
class Diffusion:
    def __init__(self, noise_steps=1000, beta_start=1e-4, beta_end=0.02, img_size=64, device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.noise_steps = noise_steps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.img_size = img_size
        self.device = device

        self.beta = self.prepare_noise_schedule().to(device)
        self.alpha = 1. - self.beta
        self.alpha_hat = torch.cumprod(self.alpha, dim=0)

    def prepare_noise_schedule(self):
        return torch.linspace(self.beta_start, self.beta_end, self.noise_steps)

    def noise_images(self, x, t):
        t_dev = t.to(x.device)
        alpha_hat = self.alpha_hat.to(x.device)[t_dev]
        sqrt_alpha_hat = torch.sqrt(alpha_hat)[:, None, None, None]
        sqrt_one_minus_alpha_hat = torch.sqrt(1 - alpha_hat)[:, None, None, None]
        Ɛ = torch.randn_like(x)
        return sqrt_alpha_hat * x + sqrt_one_minus_alpha_hat * Ɛ, Ɛ

    def sample_timesteps(self, n):
        return torch.randint(low=1, high=self.noise_steps, size=(n,))

    def sample(self, model, n, lat):
        if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
            raise ValueError(f"n must be a positive integer, got {n}.")
        if lat.ndim != 4:
            raise ValueError(f"Expected 4D conditioning tensor lat [B, C, H, W], got shape {tuple(lat.shape)}.")
        if lat.shape[0] not in (1, n):
            raise ValueError(f"Batch size mismatch: lat has batch size {lat.shape[0]}, expected 1 or {n}.")

        print(f"Sampling {n} new images....")
        model_param = next(model.parameters(), None)
        target_device = model_param.device if model_param is not None else lat.device
        lat = lat.to(target_device)

        alpha_schedule = self.alpha.to(target_device)
        alpha_hat_schedule = self.alpha_hat.to(target_device)
        beta_schedule = self.beta.to(target_device)

        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                x = torch.randn((n, 1, self.img_size, self.img_size), device=target_device, dtype=lat.dtype)
                for i in tqdm(reversed(range(1, self.noise_steps)), position=0):
                    t = torch.full((n,), i, dtype=torch.long, device=target_device)
                    predicted_noise = model(x, t, lat)
                    alpha = alpha_schedule[t][:, None, None, None]
                    alpha_hat = alpha_hat_schedule[t][:, None, None, None]
                    beta = beta_schedule[t][:, None, None, None]
                    if i > 1:
                        noise = torch.randn_like(x)
                    else:
                        noise = torch.zeros_like(x)
                    x = 1 / torch.sqrt(alpha) * (x - ((1 - alpha) / (torch.sqrt(1 - alpha_hat))) * predicted_noise) + torch.sqrt(beta) * noise
        finally:
            if was_training:
                model.train()

        x = (x.clamp(-1, 1) + 1) / 2
        x_min = torch.amin(x, dim=(1, 2, 3), keepdim=True)
        x_max = torch.amax(x, dim=(1, 2, 3), keepdim=True)
        denom = x_max - x_min
        x = torch.where(denom > 0, (x - x_min) / denom.clamp(min=1e-12), torch.zeros_like(x))
        return x



 