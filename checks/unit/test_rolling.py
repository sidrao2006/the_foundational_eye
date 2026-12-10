import numpy as np
import pytest
import torch
from PIL import Image

from probing.adapters.registry import build_adapter
from probing.buffer import block_path, write_block
from probing.config import ModelSpec
from probing.features import Readouts
from probing.loader import crop_batches

DEVICE = torch.device("cpu")


@pytest.fixture(scope="module")
def adapter():
    spec = ModelSpec(adapter="timm_vit", arch="vit_tiny_patch16_224", random_init_seed=0)
    return build_adapter(spec)


def make_crops(tmp_path, n=3):
    rng = np.random.default_rng(0)
    paths = []
    for i in range(n):
        path = tmp_path / f"{i}.png"
        Image.fromarray(rng.integers(0, 255, (224, 224), dtype=np.uint8)).save(path)
        paths.append(path)
    return paths


def test_rolling_blocks_through_disk_match_one_unbroken_forward_pass(adapter, tmp_path):
    paths = make_crops(tmp_path)
    features = tmp_path / "features"
    readouts = Readouts.empty(adapter, len(paths), DEVICE, with_patches=True)
    for block in range(adapter.n_blocks + 1):
        last = block == adapter.n_blocks
        write_block(adapter, block, features, crop_batches(paths, 2, 0) if block == 0 else None, len(paths), 2, DEVICE,
                    store=not last, sink=(lambda start, tokens: readouts.add(adapter, start, tokens)) if last else None)
    pixels = torch.stack([torch.from_numpy(np.asarray(Image.open(p), dtype=np.float32) / 255) for p in paths])
    with torch.inference_mode():
        reference = adapter.model.forward_features(adapter.normalise(pixels))
    assert torch.allclose(readouts.cls.float(), reference[:, 0], atol=2e-3)
    assert torch.allclose(readouts.mean.float(), reference[:, 1:].mean(1), atol=2e-3)
    assert readouts.patches.shape == (3, 196 * adapter.width)
    assert not block_path(features, adapter.n_blocks).exists()      # nothing follows the last block, so it is not stored
