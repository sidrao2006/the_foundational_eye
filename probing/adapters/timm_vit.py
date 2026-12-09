"""Every pretrained model except the CLIP family, as timm builds it from its Hugging Face repository: DINOv2, DINOv3, MAE, AugReg, and the untrained control."""

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from timm import create_model
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.models.eva import Eva
from torch import Tensor

from probing.adapters.base import Adapter
from probing.config import ModelSpec

IMAGE_SIZE = 224


class TimmViT(Adapter):
    def __init__(self, spec: ModelSpec):
        self.model = build_model(spec)
        self.is_eva = isinstance(self.model, Eva)         # DINOv3: rotary position terms in every block, layer scales named gamma
        self.n_blocks, self.width = len(self.model.blocks), self.model.embed_dim
        self.n_prefix = self.model.num_prefix_tokens
        self.grid = self.model.patch_embed.grid_size[0]
        if spec.random_init_seed is None:
            config = self.model.pretrained_cfg
            self.mean, self.std = config["mean"], config["std"]
            self.weight_file = Path(hf_hub_download(config["hf_hub_id"], config.get("hf_hub_filename", "model.safetensors")))
        else:
            self.mean, self.std = IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
            self.weight_file = None

    def embed(self, x: Tensor) -> Tensor:
        model = self.model
        tokens = model._pos_embed(model.patch_embed(x))
        return model.norm_pre(tokens[0] if self.is_eva else model.patch_drop(tokens))

    def rope(self) -> dict:
        """DINOv3's rotary terms, computed per call as timm's own forward does; nothing for the other models."""
        return {"rope": self.model.rope.get_embed(shape=(self.grid, self.grid))} if self.is_eva else {}

    def block(self, i: int, tokens: Tensor) -> Tensor:
        return self.model.blocks[i - 1](tokens, **self.rope())

    def block_post_attn(self, i: int, tokens: Tensor) -> Tensor:
        block = self.model.blocks[i - 1]
        attention = block.attn(block.norm1(tokens), **self.rope())
        return tokens + (block.gamma_1 * attention if self.is_eva else block.ls1(attention))

    def final_norm(self, tokens: Tensor) -> Tensor:
        return self.model.norm(tokens)


def build_model(spec: ModelSpec):
    if spec.random_init_seed is not None:
        torch.manual_seed(spec.random_init_seed)
        return create_model(spec.arch, pretrained=False, num_classes=0)
    return create_model(spec.arch, pretrained=True, num_classes=0, img_size=IMAGE_SIZE)
