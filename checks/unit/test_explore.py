import logging

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from common.io import read_parquet
from common.paths import RunPaths
from dataprep.config import CharacteriseSettings, DataprepConfig, DatasetRules, ExploreSettings, ProjectionModel
from dataprep.explore import image_properties, run_explore


def save_images(folder):
    """Five files: grey PNG, grey-looking RGB JPEG (quality 90), colour PNG, 16-bit PNG, and a corrupt one."""
    folder.mkdir(parents=True, exist_ok=True)
    pixels = np.arange(48, dtype=np.uint8).reshape(6, 8)
    Image.fromarray(pixels).save(folder / "001_L_1.png")
    Image.fromarray(pixels).convert("RGB").save(folder / "001_R_1.jpg", quality=90)
    Image.fromarray(np.stack([pixels, pixels + 1, pixels], axis=-1)).save(folder / "002_L_1.png")
    Image.fromarray(pixels.astype(np.uint16) * 256).save(folder / "003_L_1.png")
    (folder / "._001_L_1.png").write_bytes(b"not an image")


def test_image_properties_of_each_kind(tmp_path):
    save_images(tmp_path)
    grey = image_properties(tmp_path / "001_L_1.png", True)
    assert (grey["mode"], grey["bit_depth"], grey["channels"], grey["width"], grey["height"]) == ("L", 8, 1, 8, 6)
    assert grey["channels_identical"] is None
    jpeg = image_properties(tmp_path / "001_R_1.jpg", True)
    assert jpeg["channels_identical"] is True and jpeg["jpeg_quality"] == 90
    assert image_properties(tmp_path / "002_L_1.png", True)["channels_identical"] is False
    assert image_properties(tmp_path / "003_L_1.png", True)["bit_depth"] == 16
    assert "UnidentifiedImageError" in image_properties(tmp_path / "._001_L_1.png", True)["error"]


def test_explore_writes_tables_and_report(tmp_path):
    save_images(tmp_path / "data" / "toy" / "sensorA")
    (tmp_path / "data" / "toy" / "labels.csv").write_text("file,eye\n001_L_1.png,left\n")
    config = DataprepConfig(
        run_name="t", runs_root=tmp_path / "runs", seed=0, steps=("explore",), datasets_root=tmp_path / "data",
        datasets=(DatasetRules(name="toy", root="toy", extensions=(".png", ".jpg")),),
        explore=ExploreSettings(top_tokens=5, gpu_fraction=0.85, check_channels=True,
                                projection_models=(ProjectionModel("B/16", blocks=12, tokens=201, patches=196, width=768),)),
        characterise=CharacteriseSettings(images_per_subject_flag_ratio=10),
    )
    paths = RunPaths.of(config.runs_root, config.run_name)
    run_explore(config, paths, logging.getLogger("test"))

    files = read_parquet(paths.explore / "files.parquet")
    assert len(files) == 6 and files.is_image.sum() == 5 and files.error.notna().sum() == 1
    folders = read_parquet(paths.explore / "folders.parquet")
    assert folders.set_index("folder").loc[".", "n_files"] == 6 and folders.set_index("folder").loc["sensorA", "n_files"] == 5
    tokens = read_parquet(paths.explore / "tokens.parquet")
    assert tokens[(tokens.token == "001") & (tokens.depth == 1)]["count"].item() == 3
    report = (paths.explore / "report.md").read_text()
    assert "1 images failed to open" in report and "labels.csv" in report and "left" in report


def test_channel_check_is_skipped_unless_asked(tmp_path):
    save_images(tmp_path)
    assert image_properties(tmp_path / "002_L_1.png", False)["channels_identical"] is None


def test_report_says_when_channels_were_not_checked(tmp_path):
    from dataprep.explore_report import differing_channels
    rgb = pd.DataFrame({"source": ["a", "a", "b"], "channels_identical": pd.array([None, None, False], dtype="boolean")})
    assert differing_channels(rgb).to_dict() == {"a": "not checked", "b": "1"}
