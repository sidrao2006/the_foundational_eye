"""Check step `resources`: will a model's buffer and all-patch matrix fit on this machine's disk and GPU?"""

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


def check_resources(config: ChecksConfig, paths: RunPaths) -> bool:
    """Two buffer blocks against free disk; the all-patch fp16 matrix against a share of free GPU memory."""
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
        records += [
            {"model": key, "need": "disk: two buffer blocks and pooled store", "bytes": peak_buffer + pooled_store,
             "available": free_disk, "passed": peak_buffer + pooled_store <= free_disk},
            {"model": key, "need": "gpu: all-patch fp16 matrix", "bytes": patch_matrix,
             "available": int(config.resources.gpu_fraction * free_gpu), "passed": patch_matrix <= config.resources.gpu_fraction * free_gpu},
        ]
    table = pd.DataFrame(records)
    write_parquet(table, paths.checks / "resources.parquet")
    return bool(table.passed.all())
