"""The rolling block buffer: each block's output tokens go to disk, and the next block reads them back.

Only two block files ever exist (the one being probed and the one it came from), so disk use stays bounded.
"""

from collections.abc import Callable, Iterator
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from common.io import create_array, read_array
from probing.adapters.base import Adapter


def block_path(features: Path, block: int) -> Path:
    return features / "buffer" / f"block_{block}.npy"


def write_block(adapter: Adapter, block: int, features: Path, crops: Iterator[torch.Tensor] | None, n_images: int,
                batch_size: int, device: torch.device, after_attention: bool = False, store: bool = True,
                sink: Callable[[int, torch.Tensor], None] | None = None) -> None:
    """Compute block `block` for every image: pass each batch of output tokens (float32, before the final norm, on the
    device) to `sink` with its first row, and store them in the block file unless store is False.

    Block 0 reads crop batches; block l >= 1 reads block l-1 from disk. The file appears only when complete.
    With after_attention (block >= 1) the tokens are those inside block l after its attention branch.
    """
    shape = (n_images, adapter.n_prefix + adapter.n_patches, adapter.width)
    source = None if block == 0 else read_array(block_path(features, block - 1))
    start = 0
    with create_array(block_path(features, block), shape, "float32") if store else nullcontext() as target:
        batches = crops if block == 0 else (torch.from_numpy(np.array(source[i:i + batch_size]))
                                            for i in range(0, n_images, batch_size))
        for batch in batches:
            batch = batch.to(device)
            with torch.inference_mode():
                tokens = adapter.embed(adapter.normalise(batch)) if block == 0 else (adapter.block_post_attn if after_attention else adapter.block)(block, batch)
            if sink is not None:
                sink(start, tokens)
            if store:
                target[start:start + len(tokens)] = tokens.cpu().numpy()
            start += len(tokens)
    if start != n_images:
        raise RuntimeError(f"block {block}: wrote {start} images, expected {n_images}")
