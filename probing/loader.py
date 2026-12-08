"""Read the 224 px crops in a fixed order, as greyscale tensors in [0, 1]."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

CROP_SIDE = 224


class Crops(Dataset):
    def __init__(self, paths: Sequence[Path]):
        self.paths = list(paths)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        with Image.open(self.paths[index]) as image:
            if image.mode != "L" or image.size != (CROP_SIDE, CROP_SIDE):
                raise ValueError(f"{self.paths[index]}: expected a {CROP_SIDE} px greyscale PNG, got {image.mode} {image.size}")
            return torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0)


def crop_batches(paths: Sequence[Path], batch_size: int, workers: int) -> DataLoader:
    """Batches [B, 224, 224] in the order of paths."""
    return DataLoader(Crops(paths), batch_size=batch_size, shuffle=False, num_workers=workers)
