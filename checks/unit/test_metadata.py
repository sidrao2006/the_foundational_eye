import logging

import pandas as pd

from checks.unit.test_run_model import tiny_config, tiny_run
from common.io import read_parquet, write_parquet
from probing.metadata import metadata_features, run_metadata_probe


def test_metadata_features_one_hot_the_file_format_and_flag_missing_jpeg_quality():
    images = pd.DataFrame({"width": [640, 320], "height": [480, 240], "iris_r": [100.0, 50.0], "intensity_mean": [90.0, 80.0],
                           "intensity_std": [20.0, 10.0], "sharpness": [5.0, 3.0], "jpeg_quality": [85.0, None],
                           "file_format": ["JPEG", "BMP"]})
    features = metadata_features(images)
    assert features.shape == (2, 6 + 2 + 2)
    assert features[:, -2:].tolist() == [[0.0, 1.0], [1.0, 0.0]] and features[:, 7].tolist() == [0.0, 1.0]


def test_metadata_probe_writes_scores_for_every_split(tmp_path):
    config, paths = tiny_config(tmp_path), tiny_run(tmp_path)
    manifest = read_parquet(paths.manifest)
    manifest = manifest.assign(width=640, height=480, iris_r=100.0, intensity_mean=[90.0 + i for i in range(len(manifest))],
                               intensity_std=20.0, sharpness=5.0, jpeg_quality=None, file_format="BMP")
    write_parquet(manifest, paths.manifest)
    run_metadata_probe(config, paths, logging.getLogger("t"))
    scores = read_parquet(paths.metadata_results / "block_0" / "scores.parquet")
    assert set(scores.readout) == {"metadata"} and {"P1", "P2", "P3"} <= set(scores.protocol)
