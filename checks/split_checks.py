"""Check step `splits`: the rules every split must obey, and the class counts of each."""

import pandas as pd

from checks.config import ChecksConfig
from common.io import read_parquet, write_parquet
from common.paths import RunPaths, require
from common.tables import included_images

SIDES = {"train": "train", "val": "train", "test": "test"}


def check_splits(config: ChecksConfig, paths: RunPaths) -> bool:
    """No subject on both sides; every P1 image tested once; P2 test bona fide from the held-out PAI's sensors only.

    Writes checks/splits.parquet: one row per rule or count, with the value found and whether it passed.
    """
    require(paths.manifest, paths.splits)
    images = included_images(read_parquet(paths.manifest))
    splits = read_parquet(paths.splits).merge(images[["image_id", "subject", "sensor", "pai", "label"]], on="image_id")
    records = []
    for (protocol, split_id), part in splits.groupby(["protocol", "split_id"], sort=False):
        side = part.role.map(SIDES)
        shared = set(part.subject[side == "train"]) & set(part.subject[side == "test"])
        records.append(record("subjects_on_both_sides", protocol, split_id, len(shared), len(shared) == 0))
        for role in ("train", "test"):
            counts = part[part.role.isin([role, "val"] if role == "train" else [role])].label.value_counts()
            records.append(record(f"{role}_bona_fide", protocol, split_id, int(counts.get(0, 0)), counts.get(0, 0) > 0))
            records.append(record(f"{role}_attack", protocol, split_id, int(counts.get(1, 0)), counts.get(1, 0) > 0))
        if protocol == "P2":
            allowed = set(part.sensor[part.pai == split_id])
            test = part[part.role == "test"]
            stray = int(((test.label == 0) & ~test.sensor.isin(allowed)).sum())
            records.append(record("p2_test_bona_fide_from_attack_sensors", protocol, split_id, stray, stray == 0))
    tested = splits[(splits.protocol == "P1") & (splits.role == "test")].image_id
    records.append(record("p1_each_image_tested_once", "P1", "all", int(tested.duplicated().sum() + len(images) - tested.nunique()),
                          tested.is_unique and set(tested) == set(images.image_id)))
    table = pd.DataFrame(records)
    write_parquet(table, paths.checks / "splits.parquet")
    return bool(table.passed.all())


def record(check: str, protocol: str, split_id: str, value: int, passed: bool) -> dict:
    return {"check": check, "protocol": protocol, "split_id": split_id, "value": value, "passed": bool(passed)}
