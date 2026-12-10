import dataclasses
import logging

import pandas as pd
import pytest

from checks.unit.toy_data import make_toy_config
from common.io import read_parquet
from dataprep.explore import run_explore
from dataprep.manifest import build_manifest, compile_pattern

LOGGER = logging.getLogger("test")


def build(tmp_path):
    config, paths = make_toy_config(tmp_path)
    run_explore(config, paths, LOGGER)
    build_manifest(config, paths, LOGGER)
    return read_parquet(paths.manifest), paths


def test_pattern_value_maps_and_unmatched_files(tmp_path):
    manifest, paths = build(tmp_path)
    toy = manifest[manifest.dataset == "toy"].sort_values("path")
    assert len(toy) == 5
    assert toy.subject.tolist() == ["toy:001", "toy:001", "toy:002", "toy:003", "toy:003"]
    assert toy.eye.tolist() == ["left", "right", "left", "left", "right"]
    assert toy.pai.tolist() == ["bona_fide", "bona_fide", "textured_lens", "bona_fide", "bona_fide"]
    assert toy.label.tolist() == [0, 0, 1, 0, 0]
    assert manifest.image_id.is_unique and toy.image_id.str.fullmatch("toy__[0-9a-f]{16}").all()
    assert (paths.explore / "unmatched.csv").read_text().splitlines() == ["source,path", "toy,misc/notes.png"]


def test_metadata_join_constants_and_session_fallback(tmp_path):
    manifest, _ = build(tmp_path)
    kids = manifest[manifest.dataset == "kids"].sort_values("path")
    assert kids.pai.tolist() == ["bona_fide", "print", "bona_fide"] and kids.label.tolist() == [0, 1, 0]
    assert kids.sensor.unique().tolist() == ["Cross"] and kids.eye.unique().tolist() == ["unknown"]
    assert kids.subject.tolist() == ["kids:s1", "kids:s1", "kids:s2"]
    assert all(list(flags) == ["subject_from_session"] for flags in kids["flags"])


def test_rules_naming_an_unknown_field_are_rejected(tmp_path):
    config, _ = make_toy_config(tmp_path)
    bad = dataclasses.replace(config.datasets[0], constants={"colour": "red"})
    with pytest.raises(ValueError, match="colour"):
        compile_pattern(bad)


def test_identical_images_are_flagged_and_only_the_first_copy_is_kept(tmp_path):
    config, paths = make_toy_config(tmp_path)
    copy = config.datasets_root / "toy" / "B" / "Soft" / "009_L_1.png"
    copy.write_bytes((config.datasets_root / "toy" / "A" / "Soft" / "001_L_1.png").read_bytes())
    run_explore(config, paths, LOGGER)
    build_manifest(config, paths, LOGGER)
    manifest = read_parquet(paths.manifest)
    assert manifest.image_id.is_unique
    later = manifest[manifest.path.str.endswith("009_L_1.png")].iloc[0]
    first = manifest[manifest.path.str.endswith("A/Soft/001_L_1.png")].iloc[0]
    assert later.duplicate_of == first.image_id and "duplicate" in later["flags"] and pd.isna(first.duplicate_of)
    assert manifest.duplicate_of.notna().sum() == 1
    report = read_parquet_csv(paths.explore / "duplicates.csv")
    assert report.kept.tolist() == [True, False] or report.kept.tolist() == [False, True]


def read_parquet_csv(file):
    import pandas as pd
    return pd.read_csv(file)


def test_manifest_check_passes_on_a_good_manifest_and_fails_on_a_missing_field(tmp_path):
    from checks.data_checks import check_manifest
    from checks.report import all_passed
    from common.io import write_parquet
    manifest, paths = build(tmp_path)
    assert all_passed({"manifest": check_manifest(None, paths)})
    manifest.loc[0, "subject"] = None
    write_parquet(manifest, paths.manifest)
    assert not all_passed({"manifest": check_manifest(None, paths)})
