"""Turn each dataset's rules into manifest.parquet: one row per image file the rules match."""

import hashlib
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import pandas as pd

from common.io import read_parquet, write_parquet, write_text
from common.paths import RunPaths, require
from dataprep.config import DataprepConfig, DatasetRules, MetadataJoin
from dataprep.duplicates import flag_duplicates, write_duplicate_report
from dataprep.explore import NAME_SEPARATORS

FIELDS = ("sensor", "pai", "subject", "eye")
PROPERTY_COLUMNS = ("file_format", "width", "height", "mode", "bit_depth")
MANIFEST_COLUMNS = ["image_id", "path", "sha256", "dataset", "sensor", "subject", "eye", "pai", "label",
                    "flags", "duplicate_of", "single_sensor_cell", *PROPERTY_COLUMNS]
SUBJECT_FALLBACKS = {
    "session": (lambda path: PurePosixPath(path).parent.name, "subject_from_session"),
    "filename_prefix": (lambda path: NAME_SEPARATORS.split(PurePosixPath(path).name)[0], "subject_from_prefix"),
}


def build_manifest(config: DataprepConfig, paths: RunPaths, logger: logging.Logger) -> None:
    """Write manifest.parquet, and explore/unmatched.csv for image files no rule matched."""
    require(paths.explore / "files.parquet")
    files = read_parquet(paths.explore / "files.parquet")
    tables, unmatched = [], []
    for rules in config.datasets:
        images = files[(files.source == rules.name) & files.is_image]
        table, missed = apply_rules(rules, config.datasets_root / rules.root, images)
        logger.info("%s: %d images matched, %d unmatched", rules.name, len(table), len(missed))
        tables.append(table)
        unmatched += [(rules.name, path) for path in missed]
    manifest = flag_duplicates(pd.concat(tables, ignore_index=True))
    incomplete = manifest[["label", "sensor", "subject"]].isna().any(axis=1).sum()
    logger.info("%d images, %d copies of an earlier image, %d rows missing label, sensor or subject",
                len(manifest), manifest.duplicate_of.notna().sum(), incomplete)
    write_parquet(manifest, paths.manifest)
    write_duplicate_report(manifest, paths.explore / "duplicates.csv")
    write_text(pd.DataFrame(unmatched, columns=["source", "path"]).to_csv(index=False), paths.explore / "unmatched.csv")


def apply_rules(rules: DatasetRules, root: Path, images: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """The manifest rows of one dataset, and the paths its path_pattern did not match."""
    pattern = compile_pattern(rules)
    matches = {path: pattern.fullmatch(path) for path in images.path}
    unmatched = [path for path, match in matches.items() if match is None]
    table = images[[matches[path] is not None for path in images.path]][["path", *PROPERTY_COLUMNS]].reset_index(drop=True)
    groups = pd.DataFrame([matches[path].groupdict() for path in table.path]).reindex(columns=list(FIELDS))
    table = table.join(groups)
    if rules.metadata_join:
        table = join_metadata(table, rules.metadata_join, root)
    for field, mapping in rules.value_maps.items():
        table[field] = table[field].map(lambda value: mapping.get(value, value))
    for field, value in rules.constants.items():
        table[field] = value
    table = fill_subjects(table, rules)
    table["eye"] = table["eye"].astype(object).fillna("unknown")
    table["dataset"] = rules.dataset_name
    table["label"] = table["pai"].map(lambda pai: None if pd.isna(pai) else int(pai != "bona_fide")).astype("Int8")
    table["path"] = [str(root / path) for path in table.path]
    with ThreadPoolExecutor() as pool:
        table["sha256"] = list(pool.map(sha256_of, table.path))
    table["image_id"] = rules.dataset_name + "__" + table.sha256.str[:16]
    table["duplicate_of"] = None
    table["single_sensor_cell"] = None
    return table[MANIFEST_COLUMNS], unmatched


def compile_pattern(rules: DatasetRules) -> re.Pattern:
    """The dataset's path_pattern, after checking that every field name in the rules is a manifest field."""
    if rules.path_pattern is None:
        raise ValueError(f"{rules.name}: path_pattern is not set; write the dataset rules first")
    pattern = re.compile(rules.path_pattern)
    used = [*pattern.groupindex, *rules.value_maps, *rules.constants]
    if rules.metadata_join:
        used += rules.metadata_join.columns.values()
    unknown = sorted(set(used) - set(FIELDS))
    if unknown:
        raise ValueError(f"{rules.name}: {unknown} are not manifest fields {FIELDS}")
    if rules.metadata_join and rules.metadata_join.match not in ("name", "path"):
        raise ValueError(f"{rules.name}: metadata_join.match must be name or path")
    if rules.subject_fallback not in (None, *SUBJECT_FALLBACKS):
        raise ValueError(f"{rules.name}: subject_fallback must be one of {sorted(SUBJECT_FALLBACKS)} or null")
    return pattern


def join_metadata(table: pd.DataFrame, join: MetadataJoin, root: Path) -> pd.DataFrame:
    """Left join on the image's file name or its path under the root; a metadata value replaces the field."""
    metadata = pd.read_csv(root / join.file, dtype=str, keep_default_na=False)
    keys = metadata[join.key].str.replace("\\", "/", regex=False)
    if keys.duplicated().any():
        raise ValueError(f"{join.file}: column {join.key!r} holds some {join.match}s more than once")
    values = metadata.set_index(keys)[list(join.columns)].rename(columns=join.columns)
    own_keys = table.path if join.match == "path" else table.path.map(lambda path: PurePosixPath(path).name)
    for field in values.columns:
        joined = own_keys.map(values[field])
        table[field] = joined.where(joined.notna(), table[field] if field in table else None)
    return table


def fill_subjects(table: pd.DataFrame, rules: DatasetRules) -> pd.DataFrame:
    """Use the subject fallback where no subject ID was found (flagging those rows), then namespace by dataset."""
    subject = table["subject"].astype(object)
    missing = subject.isna()
    flags: list[list[str]] = [[] for _ in range(len(table))]
    if rules.subject_fallback and missing.any():
        derive, flag = SUBJECT_FALLBACKS[rules.subject_fallback]
        subject = subject.where(~missing, table["path"].map(derive))
        flags = [[flag] if absent else [] for absent in missing]
    table["subject"] = (rules.namespace + ":" + subject).where(subject.notna())
    table["flags"] = flags
    return table


def sha256_of(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
