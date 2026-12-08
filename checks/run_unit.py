"""Check step `unit`: run the pytest unit tests and record the outcome."""

import subprocess
import sys

from checks.config import ChecksConfig
from common.config import REPO_ROOT
from common.io import write_text
from common.paths import RunPaths


def run_unit(config: ChecksConfig, paths: RunPaths) -> bool:
    """Run checks/unit with pytest; write the result and its output to checks/unit.txt."""
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "checks/unit", "-q"],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    passed = run.returncode == 0
    write_text(f"result: {'passed' if passed else 'failed'}\n\n{run.stdout}{run.stderr}", paths.checks / "unit.txt")
    return passed
