"""What each model library itself computes, for the hook checks to compare the rolling engine against.

Only checks call these functions; the adapters never do. Everything here reaches into adapter.model.
"""

import open_clip
import torch
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torch import Tensor, nn
from torchvision import transforms

from probing.adapters.base import Adapter
from probing.adapters.dino_hub import DinoHub
from probing.adapters.open_clip_vit import OpenClipViT
from probing.adapters.timm_vit import TimmViT
from probing.config import ModelSpec


def block_modules(adapter: Adapter) -> nn.ModuleList:
    return adapter.model.visual.transformer.resblocks if isinstance(adapter, OpenClipViT) else adapter.model.blocks


def library_normalisation(adapter: Adapter, spec: ModelSpec) -> transforms.Normalize:
    """The mean and std the library's own evaluation transform normalises with."""
    if isinstance(adapter, OpenClipViT):
        _, _, preprocess = open_clip.create_model_and_transforms(spec.arch, pretrained=spec.pretrained)
        return next(t for t in preprocess.transforms if isinstance(t, transforms.Normalize))
    if isinstance(adapter, TimmViT) and spec.weights is None and spec.random_init_seed is None:
        config = adapter.model.pretrained_cfg
        return transforms.Normalize(config["mean"], config["std"])
    return transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)   # DINO and MAE publish ImageNet statistics


def intermediates(adapter: Adapter, x: Tensor) -> list[tuple[Tensor, Tensor]]:
    """(CLS, patch tokens) after every block, normalised by the final norm, from the library's own function."""
    model = adapter.model
    if isinstance(adapter, DinoHub):
        outputs = model.get_intermediate_layers(x, n=adapter.n_blocks, norm=True, return_class_token=True)
        return [(cls, patches) for patches, cls in outputs]
    if isinstance(adapter, TimmViT):
        outputs = model.forward_intermediates(x, indices=adapter.n_blocks, norm=True, return_prefix_tokens=True,
                                              intermediates_only=True, output_fmt="NLC")
        return [(prefix[:, 0], patches) for patches, prefix in outputs]
    outputs = model.visual.forward_intermediates(x, indices=adapter.n_blocks, normalize_intermediates=True,
                                                 intermediates_only=True, output_fmt="NLC", output_extra_tokens=True)
    return [(prefix[:, 0], patches) for patches, prefix in zip(outputs["image_intermediates"], outputs["image_intermediates_prefix"])]


def first_block_input(adapter: Adapter, x: Tensor) -> Tensor:
    """The tensor that enters the first block during the library's own forward pass, captured with a pre-hook."""
    captured = []
    handle = block_modules(adapter)[0].register_forward_pre_hook(lambda module, args: captured.append(args[0].detach()))
    try:
        adapter.model.visual(x) if isinstance(adapter, OpenClipViT) else adapter.model(x)
    finally:
        handle.remove()
    return captured[0]


def official_output(adapter: Adapter, x: Tensor) -> Tensor:
    """The pooled output of the official forward pass: the final-normed CLS token for DINO and timm models."""
    return adapter.model.encode_image(x) if isinstance(adapter, OpenClipViT) else adapter.model(x)


def assembled_embedding(adapter: Adapter, tokens: Tensor) -> Tensor:
    """The CLIP-family embedding rebuilt from the last block's tokens with our final norm and the visual tower's own pooling."""
    visual = adapter.model.visual
    if visual.final_ln_after_pool:
        pooled = visual.ln_post(visual._global_pool(tokens)[0])
    else:
        pooled = visual._global_pool(adapter.final_norm(tokens))[0]
    return pooled @ visual.proj


def after_mlp_branch(adapter: Adapter, i: int, tokens: Tensor) -> Tensor:
    """Block i's output rebuilt from its post-attention tokens plus its MLP branch."""
    block = block_modules(adapter)[i - 1]
    if isinstance(adapter, OpenClipViT):
        return tokens + block.ls_2(block.mlp(block.ln_2(tokens)))
    return tokens + block.ls2(block.mlp(block.norm2(tokens)))


def stochastic_modules_inactive(adapter: Adapter) -> bool:
    """Every module is in eval mode, so dropout and stochastic depth do nothing."""
    return not any(module.training for module in adapter.model.modules())


def activation_matches_pretrained_tag(adapter: OpenClipViT, spec: ModelSpec) -> bool:
    """OpenAI CLIP was trained with QuickGELU; loading it into a GELU architecture changes every MLP silently."""
    if spec.arch.startswith("hf-hub:"):
        return True
    wants_quick = bool(open_clip.pretrained.get_pretrained_cfg(spec.arch, spec.pretrained).get("quick_gelu", False))
    has_quick = isinstance(adapter.visual.transformer.resblocks[0].mlp.gelu, open_clip.transformer.QuickGELU)
    return wants_quick == has_quick
