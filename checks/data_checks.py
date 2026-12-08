"""Checks on the tables the data packages write."""

import pandas as pd

from checks.config import ChecksConfig
from common.io import read_parquet, write_parquet
from common.paths import RunPaths, require

REQUIRED_FIELDS = ["image_id", "path", "sha256", "dataset", "sensor", "subject", "eye", "pai", "label"]


def check_manifest(config: ChecksConfig, paths: RunPaths) -> bool:
    """Every required field set, labels 0 or 1, unique ids; report unmatched files and duplicate copies. Writes checks/manifest.parquet."""
    require(paths.manifest, paths.explore / "unmatched.csv")
    manifest = read_parquet(paths.manifest)
    unmatched = pd.read_csv(paths.explore / "unmatched.csv")
    kept = manifest[manifest.duplicate_of.isna()]
    records = [
        ("rows missing a required field", int(manifest[REQUIRED_FIELDS].isna().any(axis=1).sum()), 0),
        ("labels outside {0, 1}", int((~manifest.label.isin([0, 1])).sum()), 0),
        ("repeated image_id", int(manifest.image_id.duplicated().sum()), 0),
        ("kept images sharing a SHA-256", int(kept.sha256.duplicated().sum()), 0),
        ("files no rule matched", len(unmatched), None),
        ("copies of an earlier image (flagged, left out)", int(manifest.duplicate_of.notna().sum()), None),
    ]
    table = pd.DataFrame(records, columns=["check", "value", "tolerance"])
    table["passed"] = [pd.isna(tolerance) or value <= tolerance for value, tolerance in zip(table.value, table.tolerance)]
    paths.checks.mkdir(parents=True, exist_ok=True)
    write_parquet(table, paths.checks / "manifest.parquet")
    return bool(table.passed.all())
