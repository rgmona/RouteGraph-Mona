"""PEFT baselines used in the paper: bottleneck Adapter and LoRA."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class BottleneckAdapter(nn.Module):
    def __init__(self, dim: int, bottleneck: int = 64, dropout: float = 0.1, scale: float = 1.0):
        super().__init__()
        hidden = max(1, min(bottleneck, dim))
        self.down = nn.Linear(dim, hidden)
        self.up = nn.Linear(hidden, dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = nn.Parameter(torch.ones(1) * scale)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return self.scale * self.up(self.dropout(F.gelu(self.down(x))))


class ViTAdapterBlock(nn.Module):
    def __init__(self, original: nn.Module, dim: int = 768, bottleneck: int = 64):
        super().__init__()
        self.original = original
        self.adapter_attn = BottleneckAdapter(dim, bottleneck)
        self.adapter_mlp = BottleneckAdapter(dim, bottleneck)

    def forward(self, x: torch.Tensor):
        residual = x
        x = self.original.ln_1(x)
        x = self.original.self_attention(x, x, x, need_weights=False)[0]
        x = residual + self.original.dropout(x)
        x = x + self.adapter_attn(x)

        residual = x
        x_norm = self.original.ln_2(x)
        x = residual + self.original.dropout(self.original.mlp(x_norm))
        return x + self.adapter_mlp(x)


class SwinAdapterBlock(nn.Module):
    def __init__(self, original: nn.Module, dim: int, bottleneck: int = 64):
        super().__init__()
        self.original = original
        self.adapter_attn = BottleneckAdapter(dim, bottleneck)
        self.adapter_mlp = BottleneckAdapter(dim, bottleneck)

    def forward(self, x: torch.Tensor):
        x = x + self.original.stochastic_depth(self.original.attn(self.original.norm1(x)))
        x = x + self.adapter_attn(x)
        x = x + self.original.stochastic_depth(self.original.mlp(self.original.norm2(x)))
        return x + self.adapter_mlp(x)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for param in self.base.parameters():
            param.requires_grad = False
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout)
        self.lora_A = nn.Linear(base.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        return self.base(x) + self.lora_B(self.lora_A(self.dropout(x))) * self.scaling


class LoRAMultiheadAttention(nn.Module):
    """LoRA on the fused QKV projection of ``nn.MultiheadAttention`` (ViT)."""

    def __init__(self, base: nn.MultiheadAttention, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for param in self.base.parameters():
            param.requires_grad = False
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, base.embed_dim))
        self.lora_B = nn.Parameter(torch.zeros(3 * base.embed_dim, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(
        self,
        query,
        key,
        value,
        key_padding_mask=None,
        need_weights=True,
        attn_mask=None,
        average_attn_weights=True,
        is_causal=False,
    ):
        is_batched = query.dim() == 3
        if self.base.batch_first and is_batched:
            query, key, value = query.transpose(1, 0), key.transpose(1, 0), value.transpose(1, 0)
        in_proj_weight = self.base.in_proj_weight + (self.lora_B @ self.lora_A) * self.scaling
        attn_output, attn_weights = F.multi_head_attention_forward(
            query,
            key,
            value,
            self.base.embed_dim,
            self.base.num_heads,
            in_proj_weight,
            self.base.in_proj_bias,
            self.base.bias_k,
            self.base.bias_v,
            self.base.add_zero_attn,
            self.base.dropout,
            self.base.out_proj.weight,
            self.base.out_proj.bias,
            training=self.training,
            key_padding_mask=key_padding_mask,
            need_weights=need_weights,
            attn_mask=attn_mask,
            average_attn_weights=average_attn_weights,
            is_causal=is_causal,
        )
        if self.base.batch_first and is_batched:
            attn_output = attn_output.transpose(1, 0)
        return attn_output, attn_weights


def _replace_linears(root: nn.Module, rank: int) -> None:
    for name, child in list(root.named_children()):
        if isinstance(child, nn.Linear):
            setattr(root, name, LoRALinear(child, rank=rank))
        else:
            _replace_linears(child, rank)


def apply_lora(model: nn.Module, backbone: str, rank: int = 8) -> None:
    """ViT: LoRA on QKV and the MLP.  Swin: LoRA on the MLP linears."""
    if backbone == "vit_b_16":
        for block in model.encoder.layers:
            block.self_attention = LoRAMultiheadAttention(block.self_attention, rank=rank)
            _replace_linears(block.mlp, rank)
    else:
        for module in model.features.modules():
            if hasattr(module, "mlp"):
                _replace_linears(module.mlp, rank)
