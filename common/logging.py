"""Console and file logging for a package run, with its resolved config saved beside the log."""

import importlib.metadata
import logging
import platform
import subprocess
from datetime import datetime
from pathlib import Path

import torch
import yaml

from common.config import REPO_ROOT, RunSettings, config_to_dict
from common.io import write_text
from common.paths import RunPaths

TRACKED_PACKAGES = (
    "torch", "torchvision", "timm", "open_clip_torch", "huggingface_hub", "numpy", "pandas",
    "pyarrow", "pyyaml", "pillow", "opencv-python-headless", "matplotlib", "pytest",
)


def start_run(package: str, config: RunSettings, paths: RunPaths) -> logging.Logger:
    """Log to the console and logs/<package>_<time>.log; save the resolved config next to it."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger = _make_logger(package, paths.logs / f"{package}_{stamp}.log")
    resolved_config = yaml.safe_dump(config_to_dict(config), sort_keys=False)
    write_text(resolved_config, paths.logs / f"{package}_{stamp}.config.yaml")
    logger.info("run %s | git %s", config.run_name, git_revision())
    logger.info("python %s | %s", platform.python_version(), installed_versions())
    logger.info(gpu_summary())
    return logger


def git_revision() -> str:
    """The current commit, with '+uncommitted' when the working tree differs from it."""
    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True)

    try:
        commit = git("rev-parse", "--short", "HEAD")
        if commit.returncode != 0:
            return "unknown"
        uncommitted = "+uncommitted" if git("status", "--porcelain").stdout.strip() else ""
    except FileNotFoundError:
        return "unknown"
    return commit.stdout.strip() + uncommitted


def installed_versions() -> str:
    versions = []
    for name in TRACKED_PACKAGES:
        try:
            versions.append(f"{name}=={importlib.metadata.version(name)}")
        except importlib.metadata.PackageNotFoundError:
            versions.append(f"{name} missing")
    return " ".join(versions)


def gpu_summary() -> str:
    if not torch.cuda.is_available():
        return "cuda: not available"
    device = torch.cuda.get_device_properties(0)
    return f"cuda {torch.version.cuda}: {device.name}, {device.total_memory / 2**30:.0f} GiB"


def _make_logger(name: str, log_file: Path) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()
    log_file.parent.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    for handler in (logging.StreamHandler(), logging.FileHandler(log_file)):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger
