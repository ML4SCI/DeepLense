import torch
import torch.nn.functional as F

from torch import nn

def _sinusoidal_pos_encoding(t: torch.Tensor, channels: int) -> torch.Tensor:
    """Compute sinusoidal timestep embeddings on the same device as ``t``."""
    t_float = t.float()
    if t_float.ndim == 1:
        t_float = t_float.unsqueeze(-1)
    inv_freq = 1.0 / (
        10000
        ** (torch.arange(0, channels, 2, device=t.device).float() / channels)
    )
    pos_enc_a = torch.sin(t_float.repeat(1, channels // 2) * inv_freq)
    pos_enc_b = torch.cos(t_float.repeat(1, channels // 2) * inv_freq)
    return torch.cat([pos_enc_a, pos_enc_b], dim=-1)


class SelfAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.mha = nn.MultiheadAttention(channels, 4, batch_first=True)
        self.ln = nn.LayerNorm([channels])
        self.ff_self = nn.Sequential(
            nn.LayerNorm([channels]),
            nn.Linear(channels, channels),
            nn.GELU(),
            nn.Linear(channels, channels),
        )

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError(f"Expected 4D tensor (B, C, H, W), got shape {tuple(x.shape)}.")
        batch_size, channels, height, width = x.shape
        x_flat = x.reshape(batch_size, channels, height * width).swapaxes(1, 2)
        x_ln = self.ln(x_flat)
        attention_value, _ = self.mha(x_ln, x_ln, x_ln)
        attention_value = attention_value + x_flat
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
            return F.gelu(x+self.double_conv(x))
        else:
            return self.double_conv(x)

class Down(nn.Module):
    def __init__(self, in_channels, out_channels, emb_dim=128):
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
                out_channels,
            ),
        )

    def forward(self, x, t):
        x = self.maxpool_conv(x)
        emb = self.emb_layer(t)[:, :, None, None].repeat(1, 1, x.shape[-2], x.shape[-1])
        return x + emb

class Down_mass(nn.Module):
    def __init__(self, in_channels, out_channels, emb_dim=128):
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
                out_channels,
            ),
        )

        self.layer1 = nn.Sequential(
            nn.SiLU(),
            nn.Linear(
                emb_dim,
                out_channels
            ),
        )

        self.layer2 = nn.Sequential(
            nn.SiLU(),
            nn.Linear(
                emb_dim,
                out_channels
            ),
        )

        self.layer3 = nn.Sequential(
            nn.SiLU(),
            nn.Linear(
                emb_dim,
                out_channels
            ),
        )

        self.layer4 = nn.Sequential(
            nn.SiLU(),
            nn.Linear(
                emb_dim,
                out_channels
            ),
        )


    def forward(self, x, t, v1=None, v2=None, v3=None, v4=None):
        x = self.maxpool_conv(x)
        emb = self.emb_layer(t)[:, :, None, None].repeat(1, 1, x.shape[-2], x.shape[-1])
        out = x + emb
        for layer, val in (
            (self.layer1, v1),
            (self.layer2, v2),
            (self.layer3, v3),
            (self.layer4, v4),
        ):
            if val is not None:
                out = out + layer(val)[:, :, None, None].repeat(1, 1, x.shape[-2], x.shape[-1])
        return out


class Up(nn.Module):
    def __init__(self, in_channels, out_channels, emb_dim=128):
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
        

    def forward(self, x, skip_x, t):
        x = self.up(x)
        x = torch.cat([skip_x, x], dim=1)
        x = self.conv(x)
        emb = self.emb_layer(t)[:, :, None, None].repeat(1, 1, x.shape[-2], x.shape[-1])
        return x + emb
    
class Up_mass(nn.Module):
    def __init__(self, in_channels, out_channels, emb_dim=128):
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

        self.layer1 = nn.Sequential(
            nn.SiLU(),
            nn.Linear(
                emb_dim,
                out_channels
            ),
        )

        self.layer2 = nn.Sequential(
            nn.SiLU(),
            nn.Linear(
                emb_dim,
                out_channels
            ),
        )

        self.layer3 = nn.Sequential(
            nn.SiLU(),
            nn.Linear(
                emb_dim,
                out_channels
            ),
        )

        self.layer4 = nn.Sequential(
            nn.SiLU(),
            nn.Linear(
                emb_dim,
                out_channels
            ),
        )
        

    def forward(self, x, skip_x, t, v1=None, v2=None, v3=None, v4=None):
        x = self.up(x)
        x = torch.cat([skip_x, x], dim=1)
        x = self.conv(x)
        emb = self.emb_layer(t)[:, :, None, None].repeat(1, 1, x.shape[-2], x.shape[-1])
        out = x + emb
        for layer, val in (
            (self.layer1, v1),
            (self.layer2, v2),
            (self.layer3, v3),
            (self.layer4, v4),
        ):
            if val is not None:
                out = out + layer(val)[:, :, None, None].repeat(1, 1, x.shape[-2], x.shape[-1])
        return out

class UNet_all_conditional(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.device = config.device
        self.time_dim = config.unet.time_emb
        self.inc = DoubleConv(config.unet.input_channels, 64)
        self.down1 = Down_mass(64, 128)
        self.sa1 = SelfAttention(128)
        self.down2 = Down_mass(128, 256)
        self.sa2 = SelfAttention(256)
        self.down3 = Down_mass(256, 256)
        self.sa3 = SelfAttention(256)

        self.bot1 = DoubleConv(256, 512)
        self.bot2 = DoubleConv(512, 512)
        self.bot3 = DoubleConv(512, 256)

        self.up1 = Up_mass(512, 128)
        self.sa4 = SelfAttention(128)
        self.up2 = Up_mass(256, 64)
        self.sa5 = SelfAttention(64)
        self.up3 = Up_mass(128, 64)
        self.sa6 = SelfAttention(64)
        self.outc = nn.Conv2d(64, config.unet.output_channels, kernel_size=1)

        self.linear_1 = nn.Linear(1,config.unet.time_emb)
        self.linear_2 = nn.Linear(1,config.unet.time_emb)
        self.linear_3 = nn.Linear(1,config.unet.time_emb)
        self.linear_4 = nn.Linear(1,config.unet.time_emb)

        # if config.data.num_classes is not None:
        #     self.label_emb = nn.Embedding(config.data.num_classes, config.unet.time_emb)
        
    def pos_encoding(self, t, channels):
        return _sinusoidal_pos_encoding(t, channels)

    def forward(self, x, t, y1=None, y2=None, y3=None, y4=None):
        t = t.unsqueeze(-1).type(torch.float)
        t = self.pos_encoding(t, self.time_dim)
        #print(t.shape)
        v1 = self.linear_1(y1) if y1 is not None else None
        v2 = self.linear_2(y2) if y2 is not None else None
        v3 = self.linear_3(y3) if y3 is not None else None
        v4 = self.linear_4(y4) if y4 is not None else None

        x1 = self.inc(x)
        x2 = self.down1(x1, t, v1, v2, v3, v4)
        x2 = self.sa1(x2)
        x3 = self.down2(x2, t, v1, v2, v3, v4)
        x3 = self.sa2(x3)
        x4 = self.down3(x3, t, v1, v2, v3, v4)
        x4 = self.sa3(x4)

        x4 = self.bot1(x4)
        x4 = self.bot2(x4)
        x4 = self.bot3(x4)

        x = self.up1(x4, x3, t, v1, v2, v3, v4)
        x = self.sa4(x)
        x = self.up2(x, x2, t, v1, v2, v3, v4)
        x = self.sa5(x)
        x = self.up3(x, x1, t, v1, v2, v3, v4)
        x = self.sa6(x)
        output = self.outc(x)
        return output

