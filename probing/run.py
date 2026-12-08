"""Run the probing steps listed in probing/config.yaml."""

import logging
import sys
from collections.abc import Callable
from pathlib import Path

from common.config import load_config
from common.logging import start_run
from common.paths import RunPaths
from common.seeding import seed_everything
from probing.config import ProbingConfig
from probing.metadata import run_metadata_probe
from probing.run_model import ModelRun, load_problem, main_run, run_model
from probing.splits import run_splits

MAIN_CROP_FACTOR = 1.25


def run_models(config: ProbingConfig, paths: RunPaths, logger: logging.Logger) -> None:
    """The main study: every model in config order, on the main crops."""
    problem = load_problem(paths)
    for key, spec in config.models.items():
        run_model(key, spec, main_run(paths, key, MAIN_CROP_FACTOR), problem, config, logger)


def run_crop_ablation(config: ProbingConfig, paths: RunPaths, logger: logging.Logger) -> None:
    """End of study: CLS and mean-patch jobs of the listed models on each ablation crop factor."""
    problem = load_problem(paths)
    for factor in config.crop_ablation.factors:
        for key in config.crop_ablation.models:
            folder = paths.ablation(factor)
            run = ModelRun(paths.crops(factor), folder / "features" / key, folder / "results" / key, ("cls", "mean"), embedding=False)
            run_model(key, config.models[key], run, problem, config, logger)


def run_post_attention(config: ProbingConfig, paths: RunPaths, logger: logging.Logger) -> None:
    """Optional: the CLS and mean jobs on the tokens after each block's attention branch, for one model."""
    key = config.post_attention.model
    if key is None:
        raise ValueError("steps lists post_attention, but post_attention.model is null in probing/config.yaml")
    folder = paths.post_attention(key)
    run = ModelRun(paths.crops(MAIN_CROP_FACTOR), folder / "features", folder / "results", ("cls", "mean"), embedding=False, post_attention=True)
    run_model(key, config.models[key], run, load_problem(paths), config, logger)


STEPS: dict[str, Callable] = {"splits": run_splits, "models": run_models, "crop_ablation": run_crop_ablation,
                              "metadata_probe": run_metadata_probe, "post_attention": run_post_attention}


def main() -> None:
    config = load_config(Path(__file__).with_name("config.yaml"), ProbingConfig)
    unknown = [step for step in config.steps if step not in STEPS]
    if unknown:
        sys.exit(f"unknown probing steps {unknown}; available: {sorted(STEPS)}")
    paths = RunPaths.of(config.runs_root, config.run_name)
    logger = start_run("probing", config, paths)
    seed_everything(config.seed)
    for step in config.steps:
        STEPS[step](config, paths, logger)


if __name__ == "__main__":
    main()
