"""Run the analysis steps listed in analysis/config.yaml."""

import sys
from collections.abc import Callable
from pathlib import Path

from analysis.config import AnalysisConfig
from analysis.evaluate import run_metrics
from analysis.figures import run_figures
from analysis.hypotheses import run_hypotheses
from analysis.tables import run_tables
from common.config import load_config
from common.logging import start_run
from common.paths import RunPaths
from common.seeding import seed_everything

STEPS: dict[str, Callable] = {"metrics": run_metrics, "hypotheses": run_hypotheses, "tables": run_tables, "figures": run_figures}


def main() -> None:
    config = load_config(Path(__file__).with_name("config.yaml"), AnalysisConfig)
    unknown = [step for step in config.steps if step not in STEPS]
    if unknown:
        sys.exit(f"unknown analysis steps {unknown}; available: {sorted(STEPS)}")
    paths = RunPaths.of(config.runs_root, config.run_name)
    logger = start_run("analysis", config, paths)
    seed_everything(config.seed)
    for step in config.steps:
        STEPS[step](config, paths, logger)


if __name__ == "__main__":
    main()
