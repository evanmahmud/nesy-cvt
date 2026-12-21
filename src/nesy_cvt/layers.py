from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class LayerNorm2d(nn.Module):
    """Channel-first LayerNorm for (N, C, H, W) feature maps.

    Avoids BatchNorm2d running-statistic instability at small batch sizes.
    """

    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x = (x - mean) * torch.rsqrt(var + self.eps)
        return x * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


class DropPath(nn.Module):
    """Stochastic Depth (per-sample residual drop) for stronger generalization."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        return x.div(keep_prob) * random_tensor


class SqueezeExcite(nn.Module):
    """Centered Residual Dual Channel + Spatial Saliency Attention.

    Uses ``1 + 0.5 * tanh(...)`` gates so initialization is an exact 1.0x pass-through
    (no 0.25x sigmoid startup attenuation) while allowing dynamic 0.5x..1.5x gating.
    """

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(channels // reduction, 16)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1)
        self.spatial_gate = nn.Conv2d(2, 1, kernel_size=7, padding=3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_c = self.fc2(F.silu(self.fc1(x.mean(dim=(-2, -1), keepdim=True))))
        max_c = self.fc2(F.silu(self.fc1(x.amax(dim=(-2, -1), keepdim=True))))
        x = x * (1.0 + 0.5 * torch.tanh(avg_c + max_c))
        spatial_desc = torch.cat((x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)), dim=1)
        return x * (1.0 + 0.5 * torch.tanh(self.spatial_gate(spatial_desc)))


class SpectralMixer(nn.Module):
    """Resolution-agnostic, frequency-selective radial 2D FFT spectral mixer.

    Partitions the 2D rFFT plane into ``num_bands`` concentric radial frequency bands
    via smooth Gaussian radial basis weights. Each channel learns independent low-,
    mid-, and high-frequency complex gains while staying resolution-agnostic.
    Initializes to zero so the layer begins as an exact identity operation.
    """

    def __init__(self, channels: int, num_bands: int = 8):
        super().__init__()
        self.channels = channels
        self.num_bands = num_bands
        self.real_bands = nn.Parameter(torch.zeros(channels, num_bands))
        self.imag_bands = nn.Parameter(torch.zeros(channels, num_bands))
        centers = torch.linspace(0.0, math.sqrt(0.5), num_bands)
        self.register_buffer("band_centers", centers, persistent=False)
        self.band_sigma = float(math.sqrt(0.5) / max(num_bands - 1, 1))

    def _radial_basis(self, height: int, width: int, device: torch.device) -> torch.Tensor:
        fy = torch.fft.fftfreq(height, device=device, dtype=torch.float32)
        fx = torch.fft.rfftfreq(width, device=device, dtype=torch.float32)
        radius = torch.sqrt(fy[:, None].pow(2) + fx[None, :].pow(2))  # (H, W_r)
        diff = radius.unsqueeze(-1) - self.band_centers.to(device=device, dtype=torch.float32)
        return torch.softmax(-0.5 * (diff / self.band_sigma).pow(2), dim=-1)  # (H, W_r, B)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, _, height, width = x.shape
        orig_dtype = x.dtype
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_fp32 = x.float()
            spectrum = torch.fft.rfft2(x_fp32, norm="ortho")  # (N, C, H, W_r)
            basis = self._radial_basis(height, width, x.device)  # (H, W_r, B)

            real_gain = torch.einsum("cb,hwb->chw", torch.tanh(self.real_bands.float()), basis)
            imag_gain = torch.einsum("cb,hwb->chw", torch.tanh(self.imag_bands.float()), basis)
            gate = torch.complex(real_gain, imag_gain).unsqueeze(0)  # (1, C, H, W_r)

            mixed = spectrum * (1.0 + gate)
            restored = torch.fft.irfft2(mixed, s=(height, width), norm="ortho").to(dtype=orig_dtype)
            smoothness = (mixed.abs().mean() - spectrum.abs().mean()).abs()
        return restored, smoothness


class ConvNeXtBlock(nn.Module):
    """Large-kernel depthwise convolutional block with SE, LayerScale, and DropPath."""

    def __init__(
        self,
        dim: int,
        *,
        kernel_size: int = 7,
        mlp_ratio: float = 4.0,
        use_se: bool = True,
        dropout: float = 0.0,
        drop_path: float = 0.0,
        layer_scale_init: float = 1e-5,
        layer_norm_eps: float = 1e-6,
    ):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.dwconv = nn.Conv2d(
            dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim, bias=False
        )
        self.dwconv_local = (
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False)
            if kernel_size > 3
            else None
        )
        self.norm = nn.BatchNorm2d(dim)
        self.pwconv1 = nn.Conv2d(dim, hidden, kernel_size=1)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.se = SqueezeExcite(hidden) if use_se else nn.Identity()
        self.pwconv2 = nn.Conv2d(hidden, dim, kernel_size=1)
        self.drop2 = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.gamma = (
            nn.Parameter(layer_scale_init * torch.ones(1, dim, 1, 1))
            if layer_scale_init > 0
            else None
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x) + self.dwconv_local(x) if self.dwconv_local is not None else self.dwconv(x)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.se(x)
        x = self.pwconv2(x)
        x = self.drop2(x)
        if self.gamma is not None:
            x = self.gamma * x
        return residual + self.drop_path(x)


def _apply_2d_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    height: int,
    width: int,
    base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply 2D Rotary Position Embeddings to Q and K of shape (B, heads, H*W, head_dim)."""
    head_dim = q.shape[-1]
    half_dim = head_dim // 2
    quarter_dim = half_dim // 2

    device = q.device
    inv_freq = 1.0 / (
        base ** (torch.arange(0, quarter_dim, device=device, dtype=torch.float32) / quarter_dim)
    )
    y_pos = torch.arange(height, device=device, dtype=torch.float32)
    x_pos = torch.arange(width, device=device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(y_pos, x_pos, indexing="ij")

    angles_y = torch.outer(grid_y.reshape(-1), inv_freq)
    angles_x = torch.outer(grid_x.reshape(-1), inv_freq)

    def rotate_half(t: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
        cos = angles.cos().to(dtype=t.dtype)[None, None, :, :]
        sin = angles.sin().to(dtype=t.dtype)[None, None, :, :]
        t1, t2 = t[..., 0::2], t[..., 1::2]
        out1 = t1 * cos - t2 * sin
        out2 = t1 * sin + t2 * cos
        return torch.stack((out1, out2), dim=-1).flatten(-2)

    q_rot = torch.cat(
        (rotate_half(q[..., :half_dim], angles_y), rotate_half(q[..., half_dim:], angles_x)),
        dim=-1,
    )
    k_rot = torch.cat(
        (rotate_half(k[..., :half_dim], angles_y), rotate_half(k[..., half_dim:], angles_x)),
        dim=-1,
    )
    return q_rot, k_rot


class HybridAttentionBlock(nn.Module):
    """Hybrid Conv-CPE + 2D-RoPE Global Self-Attention + FFN block using Flash/SDPA."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        mlp_ratio: float = 4.0,
        use_rope: bool = True,
        dropout: float = 0.0,
        drop_path: float = 0.0,
        layer_scale_init: float = 1e-5,
        layer_norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.use_rope = use_rope
        self.attn_drop = dropout

        self.cpe = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.norm1 = nn.LayerNorm(dim, eps=layer_norm_eps)
        self.qkv = nn.Linear(dim, dim * 3)
        self.q_norm = nn.LayerNorm(self.head_dim, eps=layer_norm_eps)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=layer_norm_eps)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.norm2 = nn.LayerNorm(dim, eps=layer_norm_eps)
        swiglu_hidden = max(8, int(dim * mlp_ratio * 2 / 3) // 8 * 8)
        self.mlp_gate_up = nn.Linear(dim, swiglu_hidden * 2)
        self.mlp_drop1 = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.mlp_down = nn.Linear(swiglu_hidden, dim)
        self.mlp_drop2 = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.gamma1 = (
            nn.Parameter(layer_scale_init * torch.ones(dim)) if layer_scale_init > 0 else None
        )
        self.gamma2 = (
            nn.Parameter(layer_scale_init * torch.ones(dim)) if layer_scale_init > 0 else None
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        x = x + self.cpe(x)
        tokens = x.flatten(2).transpose(1, 2)

        qkv = self.qkv(self.norm1(tokens)).reshape(
            batch, height * width, 3, self.num_heads, self.head_dim
        )
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q = self.q_norm(q)
        k = self.k_norm(k)

        if self.use_rope:
            q, k = _apply_2d_rope(q, k, height, width)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.attn_drop if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).reshape(batch, height * width, channels)
        attn_out = self.proj_drop(self.proj(attn_out))
        if self.gamma1 is not None:
            attn_out = self.gamma1 * attn_out
        tokens = tokens + self.drop_path(attn_out)

        gate, up = self.mlp_gate_up(self.norm2(tokens)).chunk(2, dim=-1)
        mlp_out = self.mlp_drop2(self.mlp_down(self.mlp_drop1(F.silu(gate) * up)))
        if self.gamma2 is not None:
            mlp_out = self.gamma2 * mlp_out
        tokens = tokens + self.drop_path(mlp_out)

        return tokens.transpose(1, 2).reshape(batch, channels, height, width)


class OverlappingStem(nn.Module):
    """Overlapping convolutional stem supporting standard (4x) and CIFAR (1x) modes."""

    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        *,
        stem_mode: str = "standard",
        layer_norm_eps: float = 1e-6,
    ):
        super().__init__()
        if stem_mode == "standard":
            mid = max(embed_dim // 2, 32)
            self.net = nn.Sequential(
                nn.Conv2d(in_channels, mid, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(mid),
                nn.GELU(),
                nn.Conv2d(mid, embed_dim, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(embed_dim),
                nn.GELU(),
            )
        else:
            mid = max(embed_dim // 2, 32)
            self.net = nn.Sequential(
                nn.Conv2d(in_channels, mid, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(mid),
                nn.GELU(),
                nn.Conv2d(mid, embed_dim, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(embed_dim),
                nn.GELU(),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DownsampleLayer(nn.Module):
    """Anti-aliased dual-path downsampling (stride-2 3x3 conv + AvgPool2d 1x1 shortcut)."""

    def __init__(self, in_dim: int, out_dim: int, *, layer_norm_eps: float = 1e-6):
        super().__init__()
        self.conv = nn.Conv2d(in_dim, out_dim, kernel_size=3, stride=2, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(out_dim)
        self.pool_skip = nn.Sequential(
            nn.AvgPool2d(kernel_size=2, stride=2, ceil_mode=True),
            nn.Conv2d(in_dim, out_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.conv(x)) + self.pool_skip(x)


class SaliencyAttentionPool2d(nn.Module):
    """Foreground-focused spatial attention pooling returning pooled features and saliency map."""

    def __init__(self, dim: int):
        super().__init__()
        hidden = max(dim // 4, 16)
        self.attn = nn.Sequential(
            nn.Conv2d(dim, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, channels, height, width = x.shape
        attn_logits = self.attn(x).reshape(batch, 1, height * width)
        weights = torch.softmax(attn_logits, dim=-1)
        saliency_map = weights.reshape(batch, 1, height, width)
        attn_pooled = (x.reshape(batch, channels, height * width) * weights).sum(dim=-1)
        avg_pooled = x.mean(dim=(-2, -1))
        max_pooled = x.amax(dim=(-2, -1))
        pooled = 0.5 * attn_pooled + 0.25 * avg_pooled + 0.25 * max_pooled
        return pooled, saliency_map
