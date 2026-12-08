"""CLIP, OpenCLIP and OpenVision: the visual tower of an open_clip model."""

from pathlib import Path

import open_clip
from open_clip.pretrained import download_pretrained, download_pretrained_from_hf, get_pretrained_cfg
from torch import Tensor

from probing.adapters.base import Adapter
from probing.config import ModelSpec

HF_PREFIX = "hf-hub:"


class OpenClipViT(Adapter):
    has_embedding = True

    def __init__(self, spec: ModelSpec):
        self.model, _, _ = open_clip.create_model_and_transforms(spec.arch, pretrained=spec.pretrained)
        self.visual = self.model.visual
        preprocessing = open_clip.get_model_preprocess_cfg(self.model)
        self.mean, self.std = preprocessing["mean"], preprocessing["std"]
        self.n_blocks, self.width = len(self.visual.transformer.resblocks), self.visual.transformer.width
        self.n_prefix, self.grid = 1, self.visual.grid_size[0]
        self.weight_file = Path(weight_path(spec))

    def embed(self, x: Tensor) -> Tensor:
        return self.visual._embeds(x)

    def block(self, i: int, tokens: Tensor) -> Tensor:
        return self.visual.transformer.resblocks[i - 1](tokens)

    def block_post_attn(self, i: int, tokens: Tensor) -> Tensor:
        block = self.visual.transformer.resblocks[i - 1]
        return tokens + block.ls_1(block.attention(q_x=block.ln_1(tokens)))

    def final_norm(self, tokens: Tensor) -> Tensor:
        return self.visual.ln_post(tokens)

    def embedding(self, x: Tensor) -> Tensor:
        return self.model.encode_image(x)


def weight_path(spec: ModelSpec) -> str:
    """The cached weight file open_clip loaded (nothing is downloaded again)."""
    if spec.arch.startswith(HF_PREFIX):
        return download_pretrained_from_hf(spec.arch.removeprefix(HF_PREFIX))
    return download_pretrained(get_pretrained_cfg(spec.arch, spec.pretrained))
