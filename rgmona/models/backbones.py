"""ImageNet-pretrained torchvision backbones and parameter-freezing helpers."""

from typing import Iterable

import torch.nn as nn
from torchvision import models

BACKBONES = ("vit_b_16", "swin_b")


def make_backbone(backbone: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if backbone == "vit_b_16":
        weights = models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.vit_b_16(weights=weights)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
        return model
    if backbone == "swin_b":
        weights = models.Swin_B_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.swin_b(weights=weights)
        model.head = nn.Linear(model.head.in_features, num_classes)
        return model
    raise ValueError(f"Unsupported backbone {backbone!r}; expected one of {BACKBONES}.")


def wrap_vit_blocks(model: nn.Module, block_cls, bottleneck: int, **block_kwargs) -> None:
    layers = model.encoder.layers
    model.encoder.layers = nn.Sequential(
        *(block_cls(layers[i], dim=768, bottleneck=bottleneck, **block_kwargs) for i in range(len(layers)))
    )


def wrap_swin_blocks(model: nn.Module, block_cls, bottleneck: int, **block_kwargs) -> None:
    for index, stage in enumerate(model.features):
        if isinstance(stage, nn.Sequential) and len(stage) > 0 and hasattr(stage[0], "attn"):
            blocks = [
                block_cls(block, dim=block.norm1.normalized_shape[0], bottleneck=bottleneck, **block_kwargs)
                for block in stage
            ]
            model.features[index] = nn.Sequential(*blocks)


def wrap_blocks(model: nn.Module, backbone: str, block_cls_by_backbone: dict, bottleneck: int, **kwargs) -> None:
    if backbone == "vit_b_16":
        wrap_vit_blocks(model, block_cls_by_backbone["vit_b_16"], bottleneck, **kwargs)
    else:
        wrap_swin_blocks(model, block_cls_by_backbone["swin_b"], bottleneck, **kwargs)


def freeze_all(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = False


def unfreeze_all(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = True


def unfreeze_by_name(model: nn.Module, fragments: Iterable[str]) -> None:
    """Make trainable every parameter whose name contains one of ``fragments``."""
    wanted = tuple(fragments)
    for name, param in model.named_parameters():
        if any(fragment in name for fragment in wanted):
            param.requires_grad = True


HEAD_PARAMS = ("heads.head", "head")
