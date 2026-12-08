"""Run the dataprep steps listed in dataprep/config.yaml."""

import sys
from collections.abc import Callable
from pathlib import Path

from common.config import load_config
from common.logging import start_run
from common.paths import RunPaths
from common.seeding import seed_everything
from dataprep.characterise import run_characterise
from dataprep.config import DataprepConfig
from dataprep.explore import run_explore
from dataprep.manifest import build_manifest

STEPS: dict[str, Callable] = {"explore": run_explore, "manifest": build_manifest, "characterise": run_characterise}


def main() -> None:
    config = load_config(Path(__file__).with_name("config.yaml"), DataprepConfig)
    unknown = [step for step in config.steps if step not in STEPS]
    if unknown:
        sys.exit(f"unknown dataprep steps {unknown}; available: {sorted(STEPS)}")
    paths = RunPaths.of(config.runs_root, config.run_name)
    logger = start_run("dataprep", config, paths)
    seed_everything(config.seed)
    for step in config.steps:
        STEPS[step](config, paths, logger)


if __name__ == "__main__":
    main()
