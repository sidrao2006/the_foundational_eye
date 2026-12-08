"""Run the check steps listed in checks/config.yaml; each writes a pass or fail record under checks/."""

import sys
from collections.abc import Callable
from pathlib import Path

from checks.config import ChecksConfig
from checks.data_checks import check_manifest
from checks.hooks import check_hooks
from checks.qc import check_qc
from checks.resource_checks import check_resources
from checks.run_unit import run_unit
from checks.smoke import check_smoke
from checks.split_checks import check_splits
from common.config import load_config
from common.logging import start_run
from common.paths import RunPaths
from common.seeding import seed_everything

STEPS: dict[str, Callable[[ChecksConfig, RunPaths], bool]] = {
    "unit": run_unit, "manifest": check_manifest, "qc": check_qc, "splits": check_splits, "hooks": check_hooks,
    "resources": check_resources, "smoke": check_smoke,
}


def main() -> None:
    config = load_config(Path(__file__).with_name("config.yaml"), ChecksConfig)
    unknown = [step for step in config.steps if step not in STEPS]
    if unknown:
        sys.exit(f"unknown check steps {unknown}; available: {sorted(STEPS)}")
    paths = RunPaths.of(config.runs_root, config.run_name)
    logger = start_run("checks", config, paths)
    seed_everything(config.seed)
    outcomes = {step: STEPS[step](config, paths) for step in config.steps}
    for step, passed in outcomes.items():
        logger.info("%s: %s", step, "passed" if passed else "FAILED")
    sys.exit(0 if all(outcomes.values()) else 1)


if __name__ == "__main__":
    main()
