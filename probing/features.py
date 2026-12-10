"""The three readouts of a block, taken from its output tokens after the model's own final norm."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from probing.adapters.base import Adapter


@dataclass(frozen=True)
class Readouts:
    """Features of every image at one block, float16 on the compute device; rows follow features/<model>/index.parquet."""
    cls: Tensor                   # [N, width]: token 0
    mean: Tensor                  # [N, width]: mean of the patch tokens (prefix and registers excluded)
    patches: Tensor | None        # [N, patches * width]: every patch token in position order; only when asked for

    @classmethod
    def empty(cls, adapter: Adapter, n_images: int, device: torch.device, with_patches: bool) -> "Readouts":
        pooled = torch.empty(n_images, adapter.width, dtype=torch.float16, device=device)
        patches = torch.empty(n_images, adapter.n_patches * adapter.width, dtype=torch.float16, device=device) if with_patches else None
        return cls(pooled, torch.empty_like(pooled), patches)

    def add(self, adapter: Adapter, start: int, tokens: Tensor) -> None:
        """Fill the rows from `start` with the readouts of a batch of block-output tokens."""
        with torch.inference_mode():
            normed = adapter.final_norm(tokens)
            rows = slice(start, start + len(normed))
            self.cls[rows] = normed[:, 0].half()
            self.mean[rows] = normed[:, adapter.n_prefix:].mean(dim=1).half()
            if self.patches is not None:
                self.patches[rows] = normed[:, adapter.n_prefix:].flatten(1).half()

    def get(self, name: str) -> Tensor:
        return {"cls": self.cls, "mean": self.mean, "patches": self.patches}[name]


def store_pool(readouts: Readouts, block: int, features: Path) -> None:
    """Keep the CLS and mean readouts of this block permanently, in cls.npy and mean.npy ([blocks + 1, N, width], float16)."""
    for name in ("cls", "mean"):
        path = features / f"{name}.npy"
        pooled = np.load(path, mmap_mode="r+")
        pooled[block] = readouts.get(name).cpu().numpy()
        pooled.flush()
