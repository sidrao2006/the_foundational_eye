"""Run the analysis steps listed in analysis/config.yaml."""

from collections.abc import Callable
from pathlib import Path

from analysis.config import AnalysisConfig
from analysis.evaluate import run_metrics
from analysis.figures import run_figures
from analysis.hypotheses import run_hypotheses
from analysis.tables import run_tables
from common.runner import run_package

STEPS: dict[str, Callable] = {"metrics": run_metrics, "hypotheses": run_hypotheses, "tables": run_tables, "figures": run_figures}


def main() -> None:
    run_package("analysis", Path(__file__).with_name("config.yaml"), AnalysisConfig, STEPS)


if __name__ == "__main__":
    main()
