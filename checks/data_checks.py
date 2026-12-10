"""Checks on the tables the data packages write."""

import pandas as pd

from checks.config import ChecksConfig
from checks.report import result
from common.io import read_parquet
from common.paths import RunPaths, require

REQUIRED_FIELDS = ["image_id", "path", "sha256", "dataset", "sensor", "subject", "eye", "pai", "label"]


def check_manifest(config: ChecksConfig, paths: RunPaths) -> list[dict]:
    """Every required field set, labels 0 or 1, unique ids; report unmatched files and duplicate copies."""
    require(paths.manifest, paths.explore / "unmatched.csv")
    manifest = read_parquet(paths.manifest)
    unmatched = pd.read_csv(paths.explore / "unmatched.csv")
    kept = manifest[manifest.duplicate_of.isna()]
    counts = [
        ("rows missing a required field", int(manifest[REQUIRED_FIELDS].isna().any(axis=1).sum())),
        ("labels outside {0, 1}", int((~manifest.label.isin([0, 1])).sum())),
        ("repeated image_id", int(manifest.image_id.duplicated().sum())),
        ("kept images sharing a SHA-256", int(kept.sha256.duplicated().sum())),
    ]
    return [result(name, value, value == 0) for name, value in counts] + [
        result("files no rule matched", len(unmatched), None, "listed in explore/unmatched.csv"),
        result("copies of an earlier image (left out)", int(manifest.duplicate_of.notna().sum()), None, "listed in explore/duplicates.csv")]
