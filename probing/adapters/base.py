"""The one interface every model is used through; the rolling engine, probes and hook checks never see model code."""

from abc import ABC, abstractmethod
from pathlib import Path

import torch
from torch import Tensor, nn


class Adapter(ABC):
    """A frozen ViT split into embed, blocks 1..L and a final norm, so block outputs can be stored between blocks."""

    model: nn.Module              # the library's own model; only checks/reference.py calls its reference functions
    n_blocks: int
    width: int
    n_prefix: int                 # CLS, register and storage tokens before the patch tokens
    grid: int                     # patches per image side
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    weight_file: Path | None      # the file whose SHA-256 is pinned; None for an untrained model
    has_embedding: bool = False   # the model has a projected image embedding (CLIP family, OpenVision)

    @property
    def n_patches(self) -> int:
        return self.grid * self.grid

    @abstractmethod
    def embed(self, x: Tensor) -> Tensor:
        """Block 0: exactly the tokens that enter block 1."""

    @abstractmethod
    def block(self, i: int, tokens: Tensor) -> Tensor:
        """Residual stream after block i (1-based)."""

    @abstractmethod
    def block_post_attn(self, i: int, tokens: Tensor) -> Tensor:
        """Residual stream inside block i after its attention branch, before its MLP branch."""

    @abstractmethod
    def final_norm(self, tokens: Tensor) -> Tensor:
        """The model's own final normalisation, applied to every token."""

    def embedding(self, x: Tensor) -> Tensor | None:
        """The model's projected image embedding, for models that have one (CLIP family, OpenVision)."""
        return None

    def to(self, device: torch.device | str) -> "Adapter":
        self.model.to(device)
        return self

    def prepare(self) -> "Adapter":
        """eval mode and no gradients: dropout and stochastic depth inactive, weights frozen."""
        self.model.eval().requires_grad_(False)
        return self

    def normalise(self, pixels: Tensor) -> Tensor:
        """Greyscale [B, 224, 224] in [0, 1] to the model's input: three equal channels, its own mean and std."""
        x = pixels.unsqueeze(1).repeat(1, 3, 1, 1)
        mean = torch.tensor(self.mean, device=x.device).view(1, 3, 1, 1)
        std = torch.tensor(self.std, device=x.device).view(1, 3, 1, 1)
        return (x - mean) / std
