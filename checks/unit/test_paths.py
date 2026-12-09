from pathlib import Path

import pytest
import yaml

from common.config import REPO_ROOT
from common.paths import MAIN_CROP_FACTOR, RunPaths, require


def test_run_paths_follow_the_run_layout():
    paths = RunPaths.of(Path("/runs"), "study")
    assert paths.manifest == Path("/runs/study/manifest.parquet")
    assert paths.crops(1.25) == Path("/runs/study/crops/1.25")
    assert paths.ablation(1.5) == Path("/runs/study/ablation/crop_1.5")


def test_require_names_the_missing_inputs(tmp_path):
    existing = tmp_path / "there.txt"
    existing.write_text("x")
    require(existing)
    with pytest.raises(FileNotFoundError, match="missing.txt"):
        require(existing, tmp_path / "missing.txt")


def test_main_crop_factor_matches_the_preprocess_config():
    settings = yaml.safe_load((REPO_ROOT / "preprocess" / "config.yaml").read_text())
    assert settings["crop"]["factor"] == MAIN_CROP_FACTOR
