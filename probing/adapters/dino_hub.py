"""DINOv2 and DINOv3 (Meta's repositories, loaded through torch.hub)."""

from pathlib import Path

import torch
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torch import Tensor

from probing.adapters.base import Adapter
from probing.config import ModelSpec


class DinoHub(Adapter):
    def __init__(self, spec: ModelSpec):
        self.model = load_hub_model(spec)
        self.is_v3 = hasattr(self.model, "rope_embed")            # DINOv3 blocks take rotary position terms
        self.n_blocks, self.width = len(self.model.blocks), self.model.embed_dim
        self.n_prefix = 1 + (self.model.n_storage_tokens if self.is_v3 else self.model.num_register_tokens)
        self.grid = 224 // self.model.patch_size
        self.mean, self.std = IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
        self.weight_file = Path(spec.weights) if spec.weights else hub_checkpoint(spec.entry)

    def embed(self, x: Tensor) -> Tensor:
        tokens = self.model.prepare_tokens_with_masks(x)
        return tokens[0] if self.is_v3 else tokens

    def block(self, i: int, tokens: Tensor) -> Tensor:
        return self.model.blocks[i - 1](tokens, *self.rope())

    def block_post_attn(self, i: int, tokens: Tensor) -> Tensor:
        block = self.model.blocks[i - 1]
        attention = block.attn(block.norm1(tokens), rope=self.rope()[0]) if self.is_v3 else block.attn(block.norm1(tokens))
        return tokens + block.ls1(attention)

    def rope(self) -> tuple:
        """DINOv3's rotary terms, computed per call as its own forward does; empty for DINOv2."""
        return (self.model.rope_embed(H=self.grid, W=self.grid),) if self.is_v3 else ()

    def final_norm(self, tokens: Tensor) -> Tensor:
        model = self.model
        if self.is_v3 and model.untie_cls_and_patch_norms:        # CLS and storage tokens have a norm of their own
            split = model.n_storage_tokens + 1
            return torch.cat([model.cls_norm(tokens[:, :split]), model.norm(tokens[:, split:])], dim=1)
        return model.norm(tokens)


def load_hub_model(spec: ModelSpec):
    if spec.weights:                                              # local clone and weight file (DINOv3)
        return torch.hub.load(spec.repo, spec.entry, source="local", weights=spec.weights)
    return torch.hub.load(spec.repo, spec.entry, trust_repo=True)


def hub_checkpoint(entry: str) -> Path:
    """The file torch.hub cached for a DINOv2 entry, e.g. dinov2_vitb14_reg -> dinov2_vitb14_reg4_pretrain.pth."""
    path = Path(torch.hub.get_dir()) / "checkpoints" / (entry.replace("_reg", "_reg4") + "_pretrain.pth")
    if not path.exists():
        raise FileNotFoundError(f"expected the DINOv2 weights at {path}")
    return path
