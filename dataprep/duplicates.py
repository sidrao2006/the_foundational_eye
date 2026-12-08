"""Find images with identical bytes: the first copy in manifest order is kept, every later copy is flagged."""

from pathlib import Path

import pandas as pd

from common.io import write_text


def flag_duplicates(manifest: pd.DataFrame) -> pd.DataFrame:
    """Add duplicate_of (image_id of the first copy, else null) and make image_id unique for repeated copies.

    Copies are ranked in manifest order, so the order of the datasets in config.yaml decides which one is kept.
    """
    copy_number = manifest.groupby("sha256").cumcount()
    first = manifest.groupby("sha256").image_id.transform("first")
    manifest = manifest.copy()
    manifest["duplicate_of"] = first.where(copy_number > 0)
    manifest["image_id"] = manifest.image_id.where(copy_number == 0, manifest.image_id + "_c" + copy_number.astype(str))
    manifest["flags"] = [flags + ["duplicate"] * (copy > 0) for flags, copy in zip(manifest["flags"], copy_number)]
    return manifest


def write_duplicate_report(manifest: pd.DataFrame, file: Path) -> None:
    """One row per image that has at least one copy: its group, the kept copy and whether the copies cross datasets."""
    members = manifest[manifest.sha256.duplicated(keep=False)].sort_values(["sha256", "image_id"])
    members = members.assign(kept=members.duplicate_of.isna())
    report = members[["sha256", "kept", "dataset", "image_id", "label", "pai", "path"]]
    write_text(report.to_csv(index=False), file)
