"""Mona adapter with an optional sample-adaptive scale router.

``MonaAdapter(routed=False)`` is the original Mona block: three depth-wise
convolutions (3x3 / 5x5 / 7x7) whose outputs are summed with equal weight.

``MonaAdapter(routed=True)`` is the RouteGraph-Mona adapter.  A small router
looks at the image context (CLS / pooled token projected to ``ctx_dim`` and the
mean of the down-projected patch tokens), predicts softmax weights over the
three kernel sizes, and modulates the mixed branch with FiLM.  The per-sample
routing weights of the last forward pass are kept in ``last_route_weights`` so
that the wrapper in :mod:`rgmona.models.routegraph` can build route
signatures.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MonaAdapter(nn.Module):
    def __init__(
        self,
        dim: int,
        bottleneck: int = 64,
        dropout: float = 0.1,
        routed: bool = False,
        ctx_dim: int = 32,
    ):
        super().__init__()
        hidden = max(1, min(bottleneck, dim))
        self.hidden = hidden
        self.routed = routed
        self.last_route_weights = None

        self.norm = nn.LayerNorm(dim)
        self.gamma = nn.Parameter(torch.ones(dim) * 1e-6)
        self.gammax = nn.Parameter(torch.ones(dim))
        self.down = nn.Linear(dim, hidden)
        self.conv3 = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden)
        self.conv5 = nn.Conv2d(hidden, hidden, kernel_size=5, padding=2, groups=hidden)
        self.conv7 = nn.Conv2d(hidden, hidden, kernel_size=7, padding=3, groups=hidden)
        self.dropout = nn.Dropout(dropout)
        self.up = nn.Linear(hidden, dim)

        # Module creation order matters: it fixes the RNG stream used for the
        # default initialisation, and therefore the exact initial weights for a
        # given seed.  Keep this order.
        if routed:
            self.direct_ctx_proj = nn.Linear(dim, ctx_dim)
            self.patch_pool_proj = nn.Identity() if hidden == ctx_dim else nn.Linear(hidden, ctx_dim)
            self.film_gen = nn.Linear(ctx_dim, hidden * 2)
            self.scale_router = nn.Linear(ctx_dim, 3)
            self.ctx_fusion = nn.Sequential(
                nn.Linear(ctx_dim * 2, ctx_dim),
                nn.GELU(),
                nn.Linear(ctx_dim, ctx_dim),
            )
        else:
            self.direct_ctx_proj = None
            self.patch_pool_proj = None
            self.film_gen = None
            self.scale_router = None
            self.ctx_fusion = None

        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.down.bias)
        for conv in (self.conv3, self.conv5, self.conv7):
            nn.init.normal_(conv.weight, std=0.02)
            if conv.bias is not None:
                nn.init.zeros_(conv.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        if routed:
            # Zero init: the router starts uniform (1/3 per kernel) and FiLM
            # starts as the identity, so step 0 equals plain Mona.
            nn.init.zeros_(self.film_gen.weight)
            nn.init.zeros_(self.film_gen.bias)
            nn.init.zeros_(self.scale_router.weight)
            nn.init.zeros_(self.scale_router.bias)

    def _route(self, z: torch.Tensor, cond: torch.Tensor):
        cls_ctx = F.normalize(self.direct_ctx_proj(cond), dim=-1)
        patch_ctx = F.normalize(self.patch_pool_proj(z).mean(dim=1), dim=-1)
        return self.ctx_fusion(torch.cat([cls_ctx, patch_ctx], dim=-1))

    def _filters(self, x: torch.Tensor, h: int, w: int, cond: torch.Tensor):
        b, n, _ = x.shape
        z = self.down(self.norm(x) * self.gamma + x * self.gammax)
        z_2d = z.reshape(b, h, w, -1).permute(0, 3, 1, 2).contiguous()
        a3 = self.conv3(z_2d)
        a5 = self.conv5(z_2d)
        a7 = self.conv7(z_2d)

        if self.routed:
            ctx = self._route(z, cond)
            weights = F.softmax(self.scale_router(ctx), dim=-1)
            # x3 keeps the scale of the unrouted sum a3 + a5 + a7.
            a = 3.0 * (
                weights[:, 0, None, None, None] * a3
                + weights[:, 1, None, None, None] * a5
                + weights[:, 2, None, None, None] * a7
            )
            film_gamma, film_beta = self.film_gen(ctx).chunk(2, dim=-1)
            a = (1 + film_gamma[:, :, None, None]) * a + film_beta[:, :, None, None]
            self.last_route_weights = weights
        else:
            a = a3 + a5 + a7

        a = a.permute(0, 2, 3, 1).reshape(b, n, -1).contiguous()
        return self.up(self.dropout(F.gelu(a)))

    def forward_vit(self, x: torch.Tensor):
        """x: (B, 1 + H*W, C) with the CLS token first."""
        self.last_route_weights = None
        cls_token = x[:, :1]
        patches = x[:, 1:]
        side = int(math.sqrt(patches.shape[1]))
        if side * side != patches.shape[1]:
            # Non-square token grid: fall back to a plain bottleneck adapter.
            return x + self.up(self.dropout(F.gelu(self.down(self.norm(x) * self.gamma + x * self.gammax))))
        out = patches + self._filters(patches, side, side, cond=cls_token.squeeze(1))
        return torch.cat([cls_token, out], dim=1)

    def forward_swin(self, x: torch.Tensor):
        """x: (B, H, W, C)."""
        self.last_route_weights = None
        b, h, w, c = x.shape
        flat = x.reshape(b, h * w, c)
        cond = flat.mean(dim=1)
        return (flat + self._filters(flat, h, w, cond=cond)).reshape(b, h, w, c)


class ViTMonaBlock(nn.Module):
    """torchvision ViT encoder block with Mona after attention and after the MLP."""

    def __init__(self, original: nn.Module, dim: int = 768, bottleneck: int = 64, **mona_kwargs):
        super().__init__()
        self.original = original
        self.mona_attn = MonaAdapter(dim, bottleneck, **mona_kwargs)
        self.mona_mlp = MonaAdapter(dim, bottleneck, **mona_kwargs)

    def forward(self, x: torch.Tensor):
        residual = x
        x = self.original.ln_1(x)
        x = self.original.self_attention(x, x, x, need_weights=False)[0]
        x = residual + self.original.dropout(x)
        x = self.mona_attn.forward_vit(x)

        residual = x
        x_norm = self.original.ln_2(x)
        x = residual + self.original.dropout(self.original.mlp(x_norm))
        return self.mona_mlp.forward_vit(x)


class SwinMonaBlock(nn.Module):
    """torchvision Swin block with Mona after attention and after the MLP."""

    def __init__(self, original: nn.Module, dim: int, bottleneck: int = 64, **mona_kwargs):
        super().__init__()
        self.original = original
        self.mona_attn = MonaAdapter(dim, bottleneck, **mona_kwargs)
        self.mona_mlp = MonaAdapter(dim, bottleneck, **mona_kwargs)

    def forward(self, x: torch.Tensor):
        x = x + self.original.stochastic_depth(self.original.attn(self.original.norm1(x)))
        x = self.mona_attn.forward_swin(x)
        x = x + self.original.stochastic_depth(self.original.mlp(self.original.norm2(x)))
        return self.mona_mlp.forward_swin(x)
