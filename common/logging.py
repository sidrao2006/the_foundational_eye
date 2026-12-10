"""One log for the whole study, logs/run.log (appended to), beside the console. A failure leaves its traceback in it."""

import logging
import sys
from pathlib import Path

from common.config import RunSettings
from common.paths import RunPaths


def start_run(package: str, config: RunSettings, paths: RunPaths) -> logging.Logger:
    """Log to the console and to logs/run.log; an uncaught error is logged with its traceback before the process exits."""
    logger = _make_logger(package, paths.logs / "run.log")
    logger.info("%s | run %s | steps: %s", package, config.run_name, ", ".join(config.steps))
    sys.excepthook = lambda kind, error, trace: logger.critical("%s failed", package, exc_info=(kind, error, trace))
    return logger


def labelled(logger: logging.Logger, label: str) -> logging.LoggerAdapter:
    """The logger with `label` (a model name, say) in front of every message."""
    class Labelled(logging.LoggerAdapter):
        def process(self, msg, kwargs):
            return f"{label} | {msg}", kwargs
    return Labelled(logger)


def _make_logger(name: str, log_file: Path) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()
    log_file.parent.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    for handler in (logging.StreamHandler(), logging.FileHandler(log_file)):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger
