"""MAE, AugReg and the untrained control, all timm VisionTransformers."""

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from timm import create_model
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torch import Tensor

from probing.adapters.base import Adapter
from probing.config import ModelSpec


class TimmViT(Adapter):
    def __init__(self, spec: ModelSpec):
        self.model = build_model(spec)
        self.n_blocks, self.width = len(self.model.blocks), self.model.embed_dim
        self.n_prefix = self.model.num_prefix_tokens
        self.grid = self.model.patch_embed.grid_size[0]
        if spec.weights is None and spec.random_init_seed is None:         # AugReg: downloaded by timm
            config = self.model.pretrained_cfg
            self.mean, self.std = config["mean"], config["std"]
            self.weight_file = Path(hf_hub_download(config["hf_hub_id"], config.get("hf_hub_filename", "model.safetensors")))
        else:                                                               # MAE file or untrained: ImageNet statistics
            self.mean, self.std = IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
            self.weight_file = Path(spec.weights) if spec.weights else None

    def embed(self, x: Tensor) -> Tensor:
        model = self.model
        return model.norm_pre(model.patch_drop(model._pos_embed(model.patch_embed(x))))

    def block(self, i: int, tokens: Tensor) -> Tensor:
        return self.model.blocks[i - 1](tokens)

    def block_post_attn(self, i: int, tokens: Tensor) -> Tensor:
        block = self.model.blocks[i - 1]
        return tokens + block.ls1(block.attn(block.norm1(tokens)))

    def final_norm(self, tokens: Tensor) -> Tensor:
        return self.model.norm(tokens)


def build_model(spec: ModelSpec):
    if spec.random_init_seed is not None:
        torch.manual_seed(spec.random_init_seed)
        return create_model(spec.arch, pretrained=False, num_classes=0)
    if spec.weights is None:
        return create_model(spec.arch, pretrained=True, num_classes=0)
    model = create_model(spec.arch, pretrained=False, num_classes=0)
    state = torch.load(spec.weights, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state.get("model", state), strict=False)
    if unexpected or any(not name.startswith("head") for name in missing):
        raise ValueError(f"{spec.weights} does not match {spec.arch}: missing {missing}, unexpected {unexpected}")
    return model
