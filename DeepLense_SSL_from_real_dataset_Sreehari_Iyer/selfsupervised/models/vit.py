# adapted from
#     https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/vision_transformer.py
#     https://github.com/facebookresearch/dino/blob/main/vision_transformer.py

import math
import torch
import torch.nn as nn
import numpy as np
from .patch_embedding_layer import patch_embedding, channel_vit_patch_embedding
from typing import Union, Tuple

class Attention(nn.Module):
    def __init__(
            self,
            dim: int,
            num_heads: int = 8,
            qkv_bias: bool = False,
            qk_norm: bool = False,
            attn_drop: float = 0.,
            proj_drop: float = 0.,
            norm_layer: nn.Module = nn.LayerNorm,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0,\
            f'dim={dim} is not divisible by num_heads={num_heads}'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        if isinstance(self.q_norm, nn.LayerNorm):
            q, k = self.q_norm(q), self.k_norm(k)
        elif isinstance(self.q_norm, nn.BatchNorm1d):
            q = q.permute(0, 2, 1, 3).reshape(-1, N, self.head_dim)  # (B*H, N, D)
            k = k.permute(0, 2, 1, 3).reshape(-1, N, self.head_dim)  # (B*H, N, D)
    
            q = self.q_norm(q.permute(0, 2, 1)).permute(0, 2, 1).reshape(B, self.num_heads, N, self.head_dim)
            k = self.k_norm(k.permute(0, 2, 1)).permute(0, 2, 1).reshape(B, self.num_heads, N, self.head_dim)


        q = q * self.scale
        attn = q @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x, attn

def drop_path(x, drop_prob: float = 0., training: bool = False, scale_by_keep: bool = True):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = torch.bernoulli(
        torch.empty(shape, dtype=x.dtype, device=x.device).fill_(keep_prob)
    )
    if keep_prob > 0.0 and scale_by_keep:
        random_tensor.div_(keep_prob)
    return x * random_tensor

class DropPath(nn.Module):
    def __init__(
            self,
            drop_prob: float = 0.,
            scale_by_keep: bool = True
        ):
        super().__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training, self.scale_by_keep)

class MLP(nn.Module):
    def __init__(
            self, 
            input_dim: int, 
            hidden_dim: int = None, 
            output_dim: int = None, 
            activation = nn.GELU, 
            mlp_drop=0.
        ):
        super().__init__()
        output_dim = output_dim if output_dim is not None else input_dim
        self.mlp_layers = nn.Sequential(
                            nn.Linear(input_dim, hidden_dim),
                            activation(),
                            nn.Linear(hidden_dim, output_dim)
                        )
        self.dropout = nn.Dropout(mlp_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.mlp_layers(x)
        x = self.dropout(x)
        return x
        
class Block(nn.Module):
    def __init__(
            self,
            dim: int,
            num_heads: int,
            mlp_ratio: float = 4.,
            qkv_bias: bool = False,
            qk_norm: bool = False,
            proj_drop: float = 0.,
            attn_drop: float = 0.,
            drop_path_rate: float = 0.,
            activation: nn.Module = nn.GELU,
            norm_layer: nn.Module = nn.LayerNorm,
        ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            norm_layer=norm_layer,
        )
        self.drop_path1 = DropPath(drop_path_rate) if drop_path_rate > 0. else nn.Identity()

        self.norm2 = norm_layer(dim)
        self.mlp = MLP(
            input_dim=dim,
            hidden_dim=int(dim * mlp_ratio),
            activation=activation,
            mlp_drop=proj_drop,
        )
        self.drop_path2 = DropPath(drop_path_rate) if drop_path_rate > 0. else nn.Identity()

    def _apply_norm(self, norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
        """Apply token-wise or channel-first BatchNorm1d normalization consistently."""
        if isinstance(norm, nn.BatchNorm1d):
            return norm(x.permute(0, 2, 1)).permute(0, 2, 1)
        return norm(x)

    def get_attn(self, x: torch.Tensor) -> torch.Tensor:
        _, attn = self.attn(self._apply_norm(self.norm1, x))
        return attn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, _ = self.attn(self._apply_norm(self.norm1, x))
        x = x + self.drop_path1(y)
        x = x + self.drop_path2(self.mlp(self._apply_norm(self.norm2, x)))
        return x

class VisionTransformer(nn.Module):
    def __init__(
            self,
            image_size: Union[int, Tuple[int, int]],
            input_channels: int,
            patch_size: Union[int, Tuple[int, int]] = 16,
            patch_embedding_type: str = "vit",
            num_classes: int = 0, 
            embed_dim: int = 768,
            depth: int = 12,
            drop_path_rate: float = 0.1,
            num_heads: int = 12,
            mlp_ratio: int = 4.,
            qkv_bias: bool = True,
            qk_norm: bool = False,
            proj_drop: float = 0.,
            attn_drop: float = 0.,
            pos_drop_rate: float = 0.,
            head_drop_rate: float = 0.,
            class_token: bool = True,
            use_fc_norm: bool = False,
            head: nn.Module = None,
            norm_layer: nn.Module = nn.LayerNorm,
            use_dense_prediction: bool = False,
            return_all_tokens=False,
            masked_im_modeling=False
        ):
        super().__init__()

        if isinstance(image_size, list):
            image_size = tuple(image_size)
        self.image_size = image_size \
                            if isinstance(image_size, tuple) \
                                else (image_size, image_size)
        
        assert isinstance(patch_size, (tuple, int))
        self.patch_size = patch_size \
                            if isinstance(patch_size, tuple) \
                                else (patch_size, patch_size)
        self.patch_embedding_type = patch_embedding_type
        self.return_all_tokens = return_all_tokens
        if patch_embedding_type == "vit":
            self.patch_embed = patch_embedding(
                        self.image_size, self.patch_size,
                        input_channels, embed_dim,
                    )
        elif patch_embedding_type == "channel_vit":     
            self.patch_embed = channel_vit_patch_embedding( 
                        self.image_size, self.patch_size,
                        input_channels, embed_dim,
                    )
        else:
            raise ValueError(f"Unsupported patch_embedding_type: {patch_embedding_type!r}")
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) 
        self.num_prefix_tokens = 1 if class_token else 0
        self.use_dense_prediction = use_dense_prediction
        if self.patch_embedding_type == "vit":
            self.embed_len = self.patch_embed.num_patches + self.num_prefix_tokens     
            self.pos_embed = nn.Parameter(torch.zeros(1, self.embed_len, embed_dim))
        elif self.patch_embedding_type == "channel_vit":
            self.embed_len = self.patch_embed.num_patches // input_channels + self.num_prefix_tokens
            # self.pos_embed = nn.Parameter(torch.zeros(1, self.embed_len, embed_dim))
            self.pos_embed = nn.Parameter(torch.zeros(1, self.embed_len, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        
        self.masked_im_modeling = masked_im_modeling
        self.return_all_tokens = return_all_tokens
        self.pos_drop = nn.Dropout(p=pos_drop_rate)

        self.norm_layer = norm_layer(embed_dim) \
                                if norm_layer is not None else nn.Identity()
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]

        self.blocks = nn.Sequential(*[
                            Block(
                                dim=embed_dim,
                                num_heads=num_heads,
                                mlp_ratio=mlp_ratio,
                                qkv_bias=qkv_bias,
                                #qk_scale=qk_scale,
                                proj_drop=proj_drop,
                                attn_drop=attn_drop, 
                                drop_path_rate=dpr[i], 
                                norm_layer=norm_layer)
                                for i in range(depth)
                            ])
        self.norm = norm_layer(embed_dim)

        self.embed_dim = embed_dim
        
        # Classifier Head
        self.fc_norm = norm_layer(self.embed_dim) if use_fc_norm else nn.Identity()
        self.head_drop = nn.Dropout(head_drop_rate) if head is not None else nn.Identity()
        self.head = head 
                                  

        if class_token:
            nn.init.trunc_normal_(self.cls_token, std=.02)
        
        # masked image modeling
        self.masked_im_modeling = masked_im_modeling
        if masked_im_modeling:
            self.masked_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
            nn.init.trunc_normal_(self.masked_embed, std=0.02)
            
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=.02)
            # nn.init.xavier_uniform(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.zeros_(m.bias)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.BatchNorm1d):
            nn.init.zeros_(m.bias)
            nn.init.constant_(m.weight, 1.0)

    def interpolate_pos_encoding(
        self, x: torch.Tensor, w: int, h: int, c: int = None
    ) -> torch.Tensor:
        """Interpolate learned 2D patch positional embeddings to match ``(h, w)`` spatial dimensions."""
        npatch = x.shape[1] - 1
        N = self.pos_embed.shape[1] - 1
        base_h = self.image_size[0] // self.patch_embed.patch_size[0]
        base_w = self.image_size[1] // self.patch_embed.patch_size[1]
        h0 = h // self.patch_embed.patch_size[0]
        w0 = w // self.patch_embed.patch_size[1]
        if h0 <= 0 or w0 <= 0:
            raise ValueError(
                f"Input spatial size ({h}, {w}) is smaller than patch_size {self.patch_embed.patch_size}"
            )
        if self.patch_embedding_type == "vit" and npatch == N and h0 == base_h and w0 == base_w:
            return self.pos_embed
        class_pos_embed = self.pos_embed[:, 0]
        patch_pos_embed = self.pos_embed[:, 1:]
        dim = x.shape[-1]
        # Small offset avoids floating-point truncation error in bicubic scaling.
        h0_scaled, w0_scaled = h0 + 0.1, w0 + 0.1
        patch_pos_embed = nn.functional.interpolate(
            patch_pos_embed.reshape(1, base_h, base_w, dim).permute(0, 3, 1, 2),
            scale_factor=(h0_scaled / base_h, w0_scaled / base_w),
            mode='bicubic',
        )
        assert int(h0_scaled) == patch_pos_embed.shape[-2] and int(w0_scaled) == patch_pos_embed.shape[-1]
        if self.patch_embedding_type == "vit":
            patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
        elif self.patch_embedding_type == "channel_vit":
            if c is None:
                raise ValueError("Input channel count `c` is required for channel_vit positional encoding")
            patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, 1, -1, dim)
            patch_pos_embed = patch_pos_embed.expand(1, c, -1, dim).reshape(1, -1, dim)
        return torch.cat((class_pos_embed.unsqueeze(0), patch_pos_embed), dim=1)

    def get_num_layers(self):
        return len(self.blocks)

    def mask_model(self, x, mask):
        B, L, C = x.shape
        mask_token = self.masked_embed.expand(B, L, -1)
        w = mask.flatten(1).unsqueeze(-1).type_as(mask_token)
        x = x * (1 - w) + mask_token * w
        return x
        
    def forward(self, x: torch.Tensor, return_all_tokens=None):
        mask = None
        if isinstance(x, tuple):
            x, mask = x
        if x.ndim != 4:
            raise ValueError(f"Expected 4D input tensor [B, C, H, W], got {tuple(x.shape)}")

        B, C, H, W = x.shape
        x = self.patch_embed(x) # patch linear embedding
        # mask image modeling
        if mask is not None:
            x = self.mask_model(x, mask)

        cls_tokens = self.cls_token.expand(B, -1, -1) # 32, 1, 384

        x = torch.cat((cls_tokens, x), dim=1)

        x = x + self.interpolate_pos_encoding(x, W, H, C)
        x = self.pos_drop(x)
        
        x = self.blocks(x)
        if isinstance(self.norm_layer, nn.LayerNorm):
            x = self.norm_layer(x)
        elif isinstance(self.norm_layer, nn.BatchNorm1d):
            x = self.norm_layer(x.permute(0, 2, 1)).permute(0, 2, 1)

        use_all_tokens = self.return_all_tokens if return_all_tokens is None else bool(return_all_tokens)
        if use_all_tokens:
            return x
        return x[:, 0]
