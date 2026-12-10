"""Check step `resources`: will a model's buffer fit on this machine's disk, and its all-patch matrix and MLP state on the GPU?"""

import shutil

import pandas as pd
import torch

from checks.config import ChecksConfig
from common.config import REPO_ROOT, load_config
from common.io import read_parquet, write_parquet
from common.paths import RunPaths, require
from common.tables import included_images
from probing.adapters.registry import build_adapter
from probing.config import ProbingConfig

FP32, FP16 = 4, 2
MLP_COPIES = 5                      # per seed: weights, gradients, two Adam moments, best-epoch weights


def check_resources(config: ChecksConfig, paths: RunPaths) -> bool:
    """Two buffer blocks against free disk; the all-patch fp16 matrix plus the stacked MLP state of all seeds against a
    share of free GPU memory (the all-patch MLP runs while the matrix is resident)."""
    require(paths.manifest)
    probing = load_config(REPO_ROOT / "probing" / "config.yaml", ProbingConfig)
    n_images = len(included_images(read_parquet(paths.manifest)))
    paths.root.mkdir(parents=True, exist_ok=True)
    free_disk = shutil.disk_usage(paths.root).free
    free_gpu = torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else 0
    records = []
    for key in config.resources.models:
        adapter = build_adapter(probing.models[key])
        tokens = adapter.n_prefix + adapter.n_patches
        peak_buffer = 2 * n_images * tokens * adapter.width * FP32
        pooled_store = 2 * (adapter.n_blocks + 1) * n_images * adapter.width * FP16
        patch_matrix = n_images * adapter.n_patches * adapter.width * FP16
        mlp_state = len(probing.mlp.seeds) * adapter.n_patches * adapter.width * probing.mlp.hidden * FP32 * MLP_COPIES
        records += [
            {"model": key, "need": "disk: two buffer blocks and pooled store", "bytes": peak_buffer + pooled_store,
             "available": free_disk, "passed": peak_buffer + pooled_store <= free_disk},
            {"model": key, "need": "gpu: all-patch fp16 matrix and stacked MLP state", "bytes": patch_matrix + mlp_state,
             "available": int(config.resources.gpu_fraction * free_gpu), "passed": patch_matrix + mlp_state <= config.resources.gpu_fraction * free_gpu},
        ]
    table = pd.DataFrame(records)
    write_parquet(table, paths.checks / "resources.parquet")
    return bool(table.passed.all())
