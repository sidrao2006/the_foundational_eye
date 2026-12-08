"""Seeds and deterministic PyTorch settings."""

import os
import random
import zlib

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed every generator and make PyTorch deterministic, with TF32 off."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def derived_rng(seed: int, *keys: str | int) -> np.random.Generator:
    """An independent, reproducible generator for one random choice, e.g. derived_rng(seed, "p1", "folds")."""
    entropy = [seed, *(zlib.crc32(key.encode()) if isinstance(key, str) else key for key in keys)]
    return np.random.default_rng(entropy)
