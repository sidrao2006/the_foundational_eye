import dataclasses
from pathlib import Path

import pytest

from common import config as config_module
from common.config import REPO_ROOT, ConfigError, RunSettings, load_config


@dataclasses.dataclass(frozen=True)
class Probe:
    c_grid: tuple[float, ...]
    note: str | None = None


@dataclasses.dataclass(frozen=True)
class Example(RunSettings):
    probe: Probe


VALID = """
run_name: demo
runs_root: runs
seed: 3
steps: [a, b]
probe: {c_grid: [0.1, 1]}
"""


@pytest.fixture(autouse=True)
def no_machine_file(tmp_path, monkeypatch):
    monkeypatch.setattr(config_module, "MACHINE_FILE", tmp_path / "machine.yaml")


def write_config(tmp_path: Path, text: str) -> Path:
    file = tmp_path / "package" / "config.yaml"
    file.parent.mkdir()
    file.write_text(text)
    return file


def test_valid_config_becomes_frozen_dataclasses(tmp_path):
    config = load_config(write_config(tmp_path, VALID), Example)
    assert config.steps == ("a", "b")
    assert config.probe.c_grid == (0.1, 1.0) and config.probe.note is None
    assert config.runs_root == REPO_ROOT / "runs"
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.seed = 4


@pytest.mark.parametrize("text", [
    VALID + "surprise: 1\n",
    VALID.replace("seed: 3\n", ""),
    VALID.replace("seed: 3", "seed: three"),
])
def test_unknown_missing_or_mistyped_keys_are_rejected(tmp_path, text):
    with pytest.raises(ConfigError):
        load_config(write_config(tmp_path, text), Example)


def test_machine_file_overrides_runs_root_and_package_section(tmp_path):
    config_module.MACHINE_FILE.write_text("runs_root: /elsewhere\npackage: {seed: 9}\n")
    config = load_config(write_config(tmp_path, VALID), Example)
    assert config.runs_root == Path("/elsewhere") and config.seed == 9


def test_machine_file_changes_one_key_of_a_nested_section(tmp_path):
    config_module.MACHINE_FILE.write_text("package: {probe: {note: local}}\n")
    config = load_config(write_config(tmp_path, VALID), Example)
    assert config.probe.note == "local" and config.probe.c_grid == (0.1, 1.0)


def test_steps_variable_replaces_the_steps_of_its_own_package_only(tmp_path, monkeypatch):
    file = write_config(tmp_path, VALID)
    monkeypatch.setenv("IRIS_STEPS", "package:c,d")
    assert load_config(file, Example).steps == ("c", "d")
    monkeypatch.setenv("IRIS_STEPS", "other:c,d")
    assert load_config(file, Example).steps == ("a", "b")
