"""Run the check steps listed in checks/config.yaml and report each check on the console and in checks/report.txt."""

from collections.abc import Callable
from pathlib import Path

from checks.config import ChecksConfig
from checks.data_checks import check_manifest
from checks.hooks import check_hooks
from checks.qc import check_qc
from checks.report import all_passed, write_report
from checks.resource_checks import check_resources
from checks.run_unit import run_unit
from checks.smoke import check_smoke
from checks.split_checks import check_splits
from common.paths import RunPaths
from common.runner import prepare_run

STEPS: dict[str, Callable[[ChecksConfig, RunPaths], list[dict]]] = {
    "unit": run_unit, "manifest": check_manifest, "qc": check_qc, "splits": check_splits, "hooks": check_hooks,
    "resources": check_resources, "smoke": check_smoke,
}


def main() -> None:
    config, paths, logger = prepare_run("checks", Path(__file__).with_name("config.yaml"), ChecksConfig, STEPS)
    results = {}
    for step in config.steps:
        logger.info("checks: %s", step)
        results[step] = STEPS[step](config, paths)
    logger.info("check report\n%s", write_report(results, paths.checks / "report.txt").rstrip())
    raise SystemExit(0 if all_passed(results) else 1)


if __name__ == "__main__":
    main()
