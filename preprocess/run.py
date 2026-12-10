"""Run the preprocess steps listed in preprocess/config.yaml."""

from collections.abc import Callable
from pathlib import Path

from common.runner import run_package
from preprocess.config import PreprocessConfig
from preprocess.process import run_ablation_crops, run_crops

STEPS: dict[str, Callable] = {"crops": run_crops, "ablation_crops": run_ablation_crops}


def main() -> None:
    run_package("preprocess", Path(__file__).with_name("config.yaml"), PreprocessConfig, STEPS)


if __name__ == "__main__":
    main()
