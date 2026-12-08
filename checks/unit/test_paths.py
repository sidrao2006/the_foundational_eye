from pathlib import Path

import pytest

from common.paths import RunPaths, require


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
