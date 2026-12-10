"""Check step `unit`: run the pytest unit tests."""

import subprocess
import sys

from checks.config import ChecksConfig
from checks.report import result
from common.config import REPO_ROOT
from common.paths import RunPaths


def run_unit(config: ChecksConfig, paths: RunPaths) -> list[dict]:
    """Run checks/unit with pytest; the summary line is the value, the failures are the detail."""
    run = subprocess.run([sys.executable, "-m", "pytest", "checks/unit", "-q", "--tb=short"], cwd=REPO_ROOT, capture_output=True, text=True)
    lines = (run.stdout + run.stderr).strip().splitlines()
    return [result("unit tests", lines[-1] if lines else "no output", run.returncode == 0, "" if run.returncode == 0 else "\n".join(lines[-40:]))]
