import logging

from checks.unit.toy_data import make_toy_config
from common.io import read_parquet
from dataprep.characterise import run_characterise
from dataprep.explore import run_explore
from dataprep.manifest import build_manifest

LOGGER = logging.getLogger("test")


def characterised(tmp_path):
    config, paths = make_toy_config(tmp_path)
    for step in (run_explore, build_manifest, run_characterise):
        step(config, paths, LOGGER)
    return read_parquet(paths.manifest), paths, config


def test_confound_table_counts_images_and_subjects_per_cell(tmp_path):
    _, paths, _ = characterised(tmp_path)
    table = [line.split(",") for line in paths.confound_table.read_text().splitlines()]
    assert table[0] == ["dataset", "sensor", "bona_fide", "print", "textured_lens"]
    assert ["toy", "A", "2 / 1", "0 / 0", "1 / 1"] in table and ["toy", "B", "2 / 1", "0 / 0", "0 / 0"] in table
    assert ["kids", "Cross", "2 / 2", "1 / 1", "0 / 0"] in table


def test_flags_and_single_sensor_cells(tmp_path):
    manifest, paths, _ = characterised(tmp_path)
    by_dataset = {name: group for name, group in manifest.groupby("dataset")}
    attack = lambda pai: by_dataset["toy" if pai == "textured_lens" else "kids"].query("pai == @pai")
    assert all("pai_confounded" in flags for flags in attack("textured_lens")["flags"])
    assert all("pai_confounded" not in flags for flags in manifest.query("pai == 'bona_fide'")["flags"])
    assert all("ips_over_1.2x_median" in flags for flags in by_dataset["kids"]["flags"])
    assert all("ips_over_1.2x_median" not in flags for flags in by_dataset["toy"]["flags"])
    cells = manifest.set_index("path").single_sensor_cell
    assert cells.filter(like="/A/").unique().tolist() == ["toy:A"] and cells.filter(like="/B/").isna().all()
    assert cells.filter(like="kids/").unique().tolist() == ["kids:Cross"]


def test_rerunning_characterise_changes_nothing(tmp_path):
    first, paths, config = characterised(tmp_path)
    run_characterise(config, paths, LOGGER)
    second = read_parquet(paths.manifest)
    assert [list(flags) for flags in first["flags"]] == [list(flags) for flags in second["flags"]]


def test_duplicates_are_left_out_of_the_statistics(tmp_path):
    config, paths = make_toy_config(tmp_path)
    copy = config.datasets_root / "toy" / "B" / "Soft" / "009_L_1.png"
    copy.write_bytes((config.datasets_root / "toy" / "A" / "Soft" / "001_L_1.png").read_bytes())
    for step in (run_explore, build_manifest, run_characterise):
        step(config, paths, LOGGER)
    rows = [line.split(",") for line in paths.confound_table.read_text().splitlines()]
    assert ["toy", "B", "2 / 1", "0 / 0", "0 / 0"] in rows
    assert read_parquet(paths.manifest).query("duplicate_of.notna()").single_sensor_cell.isna().all()
