"""Model factory for every method in the paper's Table 1 and Table 3.

Methods
-------
linear          frozen backbone, train the classifier head only
full            full fine-tuning
adapter         bottleneck adapters after attention and MLP
lora            LoRA (rank ``lora_rank``)
mona            Mona adapters (equal-weight 3/5/7 kernels)
mona_router     Mona + sample-adaptive scale router (Tab. 3 "Adaptive Routing")
routegraph_mona Mona + router + route anchors + online confusion graph (ours)
"""

import torch.nn as nn

from .backbones import (
    HEAD_PARAMS,
    freeze_all,
    make_backbone,
    unfreeze_all,
    unfreeze_by_name,
    wrap_blocks,
)
from .mona import SwinMonaBlock, ViTMonaBlock
from .peft import SwinAdapterBlock, ViTAdapterBlock, apply_lora
from .routegraph import RouteGraphMona

METHODS = ("linear", "full", "adapter", "lora", "mona", "mona_router", "routegraph_mona")

MONA_BLOCKS = {"vit_b_16": ViTMonaBlock, "swin_b": SwinMonaBlock}
ADAPTER_BLOCKS = {"vit_b_16": ViTAdapterBlock, "swin_b": SwinAdapterBlock}

# Trainable parameter name fragments for routed Mona (router lives inside mona_*).
MONA_PARAMS = ("mona_",)


def build_model(
    method: str,
    backbone: str,
    num_classes: int,
    pretrained: bool = True,
    adapter_dim: int = 96,
    router_dim: int = 32,
    lora_rank: int = 8,
    num_anchors: int = 1,
    route_scale: float = 30.0,
    route_margin: float = 0.05,
    graph_momentum: float = 0.95,
    graph_update: str = "online",
) -> nn.Module:
    method = method.lower()
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; expected one of {METHODS}.")
    model = make_backbone(backbone, num_classes, pretrained=pretrained)

    if method == "full":
        unfreeze_all(model)
        return model

    if method == "adapter":
        wrap_blocks(model, backbone, ADAPTER_BLOCKS, adapter_dim)
        trainable = ("adapter",) + HEAD_PARAMS
    elif method == "lora":
        apply_lora(model, backbone, rank=lora_rank)
        trainable = ("lora_",) + HEAD_PARAMS
    elif method == "mona":
        wrap_blocks(model, backbone, MONA_BLOCKS, adapter_dim)
        trainable = MONA_PARAMS + HEAD_PARAMS
    elif method in {"mona_router", "routegraph_mona"}:
        wrap_blocks(model, backbone, MONA_BLOCKS, adapter_dim, routed=True, ctx_dim=router_dim)
        trainable = MONA_PARAMS + HEAD_PARAMS
    else:  # linear
        trainable = HEAD_PARAMS

    freeze_all(model)
    unfreeze_by_name(model, trainable)

    if method == "routegraph_mona":
        # Anchors are created after the backbone so the RNG stream (and hence
        # the initial weights for a given seed) matches the research code.
        return RouteGraphMona(
            model,
            num_classes=num_classes,
            num_anchors=num_anchors,
            route_scale=route_scale,
            route_margin=route_margin,
            graph_momentum=graph_momentum,
            graph_update=graph_update,
        )
    return model
