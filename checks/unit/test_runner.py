import sys
from dataclasses import dataclass

import pytest

from common import config as config_module
from common.config import RunSettings
from common.runner import prepare_run, run_package


@dataclass(frozen=True)
class Settings(RunSettings):
    pass


@pytest.fixture(autouse=True)
def no_machine_file(tmp_path, monkeypatch):
    monkeypatch.setattr(config_module, "MACHINE_FILE", tmp_path / "no_machine.yaml")


def write_config(tmp_path, steps):
    file = tmp_path / "config.yaml"
    file.write_text(f"run_name: r\nruns_root: {tmp_path}/runs\nseed: 0\nsteps: [{steps}]\n")
    return file


def test_every_step_runs_in_order_and_one_log_collects_all_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    seen = []
    steps = {"a": lambda config, paths, logger: seen.append("a"), "b": lambda config, paths, logger: seen.append("b")}
    for _ in range(2):
        run_package("pkg", write_config(tmp_path, "a, b"), Settings, steps)
    log = (tmp_path / "runs" / "r" / "logs" / "run.log").read_text()
    assert seen == ["a", "b", "a", "b"] and log.count("pkg step 2/2: b") == 2 and "pkg | run r | steps: a, b" in log
    assert not [file for file in (tmp_path / "runs" / "r" / "logs").iterdir() if file.name != "run.log"]


def test_an_uncaught_error_leaves_its_traceback_in_the_log(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    _, paths, _ = prepare_run("pkg", write_config(tmp_path, "a"), Settings, {"a": print})
    try:
        raise ValueError("bad split")
    except ValueError:
        sys.excepthook(*sys.exc_info())
    log = (paths.logs / "run.log").read_text()
    assert "pkg failed" in log and "Traceback" in log and "ValueError: bad split" in log


def test_an_unknown_step_stops_before_anything_runs(tmp_path):
    with pytest.raises(SystemExit, match="unknown pkg steps"):
        prepare_run("pkg", write_config(tmp_path, "nope"), Settings, {"a": print})
    assert not (tmp_path / "runs").exists()
