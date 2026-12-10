"""Check step `smoke`: the whole probing run on a few hundred images, every job at every block, stopped and resumed.

Its numbers feed no decision; it only shows that every job runs and that a resumed run equals an uninterrupted one.
"""

import logging

import numpy as np
import pandas as pd

from checks.config import ChecksConfig
from common.config import REPO_ROOT, load_config
from common.io import read_parquet, write_parquet
from common.paths import MAIN_CROP_FACTOR, RunPaths, require
from common.tables import included_images
from probing import run_model as engine
from probing.config import ProbingConfig
from probing.jobs import Problem
from probing.rows import class_numbers, split_rows
from probing.splits import build_splits

STOP_AFTER = 6


def check_smoke(config: ChecksConfig, paths: RunPaths) -> bool:
    require(paths.manifest, paths.crops(MAIN_CROP_FACTOR))
    probing = load_config(REPO_ROOT / "probing" / "config.yaml", ProbingConfig)
    logger = logging.getLogger("smoke")
    images = stratified(included_images(read_parquet(paths.manifest)), config.smoke.images, config.seed, config.smoke.images_per_subject)
    splits, _ = build_splits(images, probing.splits, probing.seed)
    problem = small_problem(images, splits)
    key, spec = config.smoke.model, probing.models[config.smoke.model]
    smoke = paths.checks / "smoke"
    whole, stopped = (engine.ModelRun(paths.crops(MAIN_CROP_FACTOR), smoke / name / "features", smoke / name / "results",
                                      ("cls", "mean", "patches")) for name in ("whole", "stopped"))
    engine.run_model(key, spec, whole, problem, probing, logger)
    resumed_identical = run_stopped_and_resumed(key, spec, stopped, problem, probing, logger, whole)
    blocks = sorted(int(folder.name.split("_")[1]) for folder in whole.results.glob("block_*"))
    summary = pd.DataFrame({"block": blocks, "score_rows": [len(read_parquet(whole.results / f"block_{b}" / "scores.parquet")) for b in blocks]})
    write_parquet(summary, smoke / "summary.parquet")
    return resumed_identical


def stratified(images: pd.DataFrame, size: int, seed: int, per_subject: int) -> pd.DataFrame:
    """size images spread evenly over dataset x class cells, with at most per_subject random images of a subject in each cell."""
    rng = np.random.default_rng(seed)
    rows_of = images.groupby(["dataset", "label", "subject"]).indices
    pools = [(cell, list(rng.permutation(subjects))) for cell, subjects in images.groupby(["dataset", "label"]).subject.unique().items()]
    picked: list[int] = []
    while len(picked) < size and any(pool for _, pool in pools):
        for (dataset, label), pool in pools:
            if pool and len(picked) < size:
                rows = rng.permutation(rows_of[(dataset, label, pool.pop())])[: min(per_subject, size - len(picked))]
                picked.extend(rows.tolist())
    return images.iloc[sorted(picked)].reset_index(drop=True)


def small_problem(images: pd.DataFrame, splits: pd.DataFrame) -> Problem:
    cells = {cell: np.flatnonzero((images.single_sensor_cell == cell).to_numpy())
             for cell in sorted(images.single_sensor_cell.dropna().unique())}
    return Problem(images, split_rows(splits, pd.Index(images.image_id)), class_numbers(images), cells)


def run_stopped_and_resumed(key, spec, stopped, problem, probing, logger, whole) -> bool:
    real_jobs = engine.run_jobs

    def stop(block, *args, **kwargs):
        if block == STOP_AFTER + 1:
            raise KeyboardInterrupt
        return real_jobs(block, *args, **kwargs)

    engine.run_jobs = stop
    try:
        engine.run_model(key, spec, stopped, problem, probing, logger)
    except KeyboardInterrupt:
        logger.info("stopped after block %d, as planned", STOP_AFTER)
    finally:
        engine.run_jobs = real_jobs
    engine.run_model(key, spec, stopped, problem, probing, logger)
    same = True
    for folder in sorted(whole.results.glob("block_*")):
        try:
            pd.testing.assert_frame_equal(read_parquet(folder / "scores.parquet"), read_parquet(stopped.results / folder.name / "scores.parquet"))
        except AssertionError:
            same = False
    return same
