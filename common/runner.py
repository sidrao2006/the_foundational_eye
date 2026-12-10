"""The shared start of every package's run.py: load the config, check the steps, open the log, seed."""

import logging
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from common.config import RunSettings, load_config
from common.logging import start_run
from common.paths import RunPaths
from common.seeding import seed_everything

ConfigT = TypeVar("ConfigT", bound=RunSettings)


def prepare_run(package: str, config_file: Path, config_type: type[ConfigT],
                steps: dict[str, Callable]) -> tuple[ConfigT, RunPaths, logging.Logger]:
    """Config of `package` (its config.yaml, machine.yaml and IRIS_STEPS applied), the run's paths and its logger."""
    config = load_config(config_file, config_type)
    unknown = [step for step in config.steps if step not in steps]
    if unknown:
        sys.exit(f"unknown {package} steps {unknown}; available: {sorted(steps)}")
    paths = RunPaths.of(config.runs_root, config.run_name)
    logger = start_run(package, config, paths)
    seed_everything(config.seed)
    return config, paths, logger


def run_package(package: str, config_file: Path, config_type: type[ConfigT], steps: dict[str, Callable]) -> None:
    """The one command of a package: every step of config.yaml in order, each labelled in the log."""
    config, paths, logger = prepare_run(package, config_file, config_type, steps)
    for number, step in enumerate(config.steps, 1):
        logger.info("%s step %d/%d: %s", package, number, len(config.steps), step)
        steps[step](config, paths, logger)
