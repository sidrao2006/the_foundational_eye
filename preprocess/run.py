"""Run the preprocess steps listed in preprocess/config.yaml."""

import sys
from collections.abc import Callable
from pathlib import Path

from common.config import load_config
from common.logging import start_run
from common.paths import RunPaths
from common.seeding import seed_everything
from preprocess.config import PreprocessConfig
from preprocess.process import run_ablation_crops, run_crops

STEPS: dict[str, Callable] = {"crops": run_crops, "ablation_crops": run_ablation_crops}


def main() -> None:
    config = load_config(Path(__file__).with_name("config.yaml"), PreprocessConfig)
    unknown = [step for step in config.steps if step not in STEPS]
    if unknown:
        sys.exit(f"unknown preprocess steps {unknown}; available: {sorted(STEPS)}")
    paths = RunPaths.of(config.runs_root, config.run_name)
    logger = start_run("preprocess", config, paths)
    seed_everything(config.seed)
    for step in config.steps:
        STEPS[step](config, paths, logger)


if __name__ == "__main__":
    main()
