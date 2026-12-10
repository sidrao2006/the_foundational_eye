"""Run the dataprep steps listed in dataprep/config.yaml."""

from collections.abc import Callable
from pathlib import Path

from common.runner import run_package
from dataprep.characterise import run_characterise
from dataprep.config import DataprepConfig
from dataprep.explore import run_explore
from dataprep.manifest import build_manifest

STEPS: dict[str, Callable] = {"explore": run_explore, "manifest": build_manifest, "characterise": run_characterise}


def main() -> None:
    run_package("dataprep", Path(__file__).with_name("config.yaml"), DataprepConfig, STEPS)


if __name__ == "__main__":
    main()
