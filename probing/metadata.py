"""The metadata probe: can PAD be read from image properties alone, with no model features?"""

import logging

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from common.io import write_parquet
from common.paths import RunPaths
from probing.config import ProbingConfig
from probing.jobs import BlockResult, Problem, Run
from probing.results import ScoreTable
from probing.run_model import load_problem, save_block, ModelRun

NUMERIC = ("width", "height", "iris_r", "intensity_mean", "intensity_std", "sharpness")


def run_metadata_probe(config: ProbingConfig, paths: RunPaths, logger: logging.Logger) -> None:
    """The PAD logistic probe on manifest columns only, with the same splits and C rule as the model probes."""
    problem = load_problem(paths)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = metadata_features(problem.images).to(device)
    image_ids = pd.Index(problem.images.image_id)
    run = Run(0, problem, config, device, BlockResult(ScoreTable(image_ids, 0)), logger)
    run.logreg_task("metadata", x, "pad", problem.splits, "all")
    target = ModelRun(paths.crops(1.25), paths.metadata_results, paths.metadata_results, ("metadata",))
    save_block(target, 0, run.result)
    logger.info("metadata probe done: %d feature columns", x.shape[1])


def metadata_features(images: pd.DataFrame) -> Tensor:
    """Original size, iris radius, intensity, sharpness, file format (one-hot) and JPEG quality (with a missing flag)."""
    columns = {name: images[name].astype(float) for name in NUMERIC}
    quality = images.jpeg_quality.astype(float)
    columns["jpeg_quality"] = quality.fillna(0.0)
    columns["jpeg_quality_missing"] = quality.isna().astype(float)
    for file_format in sorted(images.file_format.dropna().unique()):
        columns[f"format_{file_format}"] = (images.file_format == file_format).astype(float)
    return torch.from_numpy(np.stack([column.to_numpy() for column in columns.values()], axis=1).astype(np.float32))
