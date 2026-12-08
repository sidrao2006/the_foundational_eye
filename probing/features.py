"""The three readouts of a block, taken from its stored tokens after the model's own final norm."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from common.io import read_array
from probing.adapters.base import Adapter
from probing.buffer import read_blocks


@dataclass(frozen=True)
class Readouts:
    """Features of every image at one block, float16 on the compute device; rows follow features/<model>/index.parquet."""
    cls: Tensor                   # [N, width]: token 0
    mean: Tensor                  # [N, width]: mean of the patch tokens (prefix and registers excluded)
    patches: Tensor | None        # [N, patches * width]: every patch token in position order; only when asked for

    def get(self, name: str) -> Tensor:
        return {"cls": self.cls, "mean": self.mean, "patches": self.patches}[name]


def read_readouts(adapter: Adapter, block_file: Path, batch_size: int, device: torch.device,
                  with_patches: bool) -> Readouts:
    n_images = len(read_array(block_file))
    cls = torch.empty(n_images, adapter.width, dtype=torch.float16, device=device)
    mean = torch.empty_like(cls)
    patches = torch.empty(n_images, adapter.n_patches * adapter.width, dtype=torch.float16, device=device) if with_patches else None
    for start, tokens in read_blocks(block_file, batch_size):
        with torch.inference_mode():
            normed = adapter.final_norm(tokens.to(device))
        rows = slice(start, start + len(normed))
        cls[rows] = normed[:, 0].half()
        mean[rows] = normed[:, adapter.n_prefix:].mean(dim=1).half()
        if patches is not None:
            patches[rows] = normed[:, adapter.n_prefix:].flatten(1).half()
    return Readouts(cls, mean, patches)


def store_pool(readouts: Readouts, block: int, features: Path) -> None:
    """Keep the CLS and mean readouts of this block permanently, in cls.npy and mean.npy ([blocks + 1, N, width], float16)."""
    for name in ("cls", "mean"):
        path = features / f"{name}.npy"
        pooled = np.load(path, mmap_mode="r+")
        pooled[block] = readouts.get(name).cpu().numpy()
        pooled.flush()
