"""Describe how the manifest's classes, sensors, datasets and subjects overlap, and mark what is confounded."""

import logging

import pandas as pd

from common.io import read_parquet, write_parquet, write_text
from common.paths import RunPaths, require
from dataprep.config import DataprepConfig

EMPTY_CELL = "0 / 0"
UNKNOWN_SENSOR = "unknown"


def run_characterise(config: DataprepConfig, paths: RunPaths, logger: logging.Logger) -> None:
    """Write the confound and images-per-subject tables, and add flags and single-sensor cells to the manifest."""
    require(paths.manifest)
    manifest = read_parquet(paths.manifest)
    kept = manifest[manifest.duplicate_of.isna()]
    ratio = config.characterise.images_per_subject_flag_ratio
    per_subject = images_per_subject(kept, ratio)
    confounded = fully_confounded_pais(kept)
    write_text(confound_table(kept).to_csv(), paths.confound_table)
    write_text(per_subject.to_csv(), paths.images_per_subject)
    flagged = list(per_subject.index[per_subject.flagged])
    manifest["flags"] = updated_flags(manifest, confounded, flagged, ratio)
    manifest["single_sensor_cell"] = single_sensor_cells(kept).reindex(manifest.index)
    write_parquet(manifest, paths.manifest)
    logger.info("fully confounded PAIs: %s | datasets with very uneven images per subject: %s", confounded, flagged)


def confound_table(manifest: pd.DataFrame) -> pd.DataFrame:
    """Rows dataset x sensor, columns bona fide and each PAI; each cell reads 'images / subjects'."""
    counts = manifest.groupby(["dataset", "sensor", "pai"], dropna=False).agg(
        images=("image_id", "size"), subjects=("subject", "nunique"))
    cells = (counts.images.astype(str) + " / " + counts.subjects.astype(str)).unstack("pai", fill_value=EMPTY_CELL)
    columns = ["bona_fide", *sorted(column for column in cells.columns if column != "bona_fide")]
    return cells.reindex(columns=columns, fill_value=EMPTY_CELL)


def fully_confounded_pais(manifest: pd.DataFrame) -> list[str]:
    """Attack types seen on one sensor only or in one dataset only: their effect cannot be told from that sensor or dataset."""
    spread = manifest[manifest.label == 1].groupby("pai").agg(
        sensors=("sensor", "nunique"), datasets=("dataset", "nunique"))
    return sorted(spread.index[(spread.sensors == 1) | (spread.datasets == 1)])


def images_per_subject(manifest: pd.DataFrame, ratio: float) -> pd.DataFrame:
    """Subjects, median and maximum images per subject for each dataset; flagged when maximum > ratio x median."""
    counts = manifest.groupby(["dataset", "subject"]).size()
    summary = counts.groupby("dataset").agg(subjects="size", median="median", maximum="max")
    summary["flagged"] = summary.maximum > ratio * summary["median"]
    return summary


def updated_flags(manifest: pd.DataFrame, confounded: list[str], flagged_datasets: list[str], ratio: float) -> list[list[str]]:
    """Each image's flags with this step's flags replaced, so rerunning the step changes nothing."""
    uneven = f"ips_over_{ratio:g}x_median"
    flags = []
    for old, pai, dataset in zip(manifest["flags"], manifest.pai, manifest.dataset):
        kept = [flag for flag in old if flag != "pai_confounded" and not flag.startswith("ips_over_")]
        flags.append(kept + ["pai_confounded"] * (pai in confounded) + [uneven] * (dataset in flagged_datasets))
    return flags


def single_sensor_cells(manifest: pd.DataFrame) -> pd.Series:
    """'<dataset>:<sensor>' for images in a dataset x sensor cell holding both bona fide and attack images.

    A cell whose sensor is unknown is never one: it may mix several devices.
    """
    both_classes = manifest.groupby(["dataset", "sensor"]).label.nunique() == 2
    mixed = {cell for cell in both_classes.index[both_classes] if cell[1] != UNKNOWN_SENSOR}
    cells = [f"{dataset}:{sensor}" if (dataset, sensor) in mixed else None
             for dataset, sensor in zip(manifest.dataset, manifest.sensor)]
    return pd.Series(cells, index=manifest.index, dtype=object)
