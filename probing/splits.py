"""Write every split once, before any model runs, so all models see identical splits.

A subject never appears on both the training and the test side of a split; both eyes travel together.
"""

import logging

import numpy as np
import pandas as pd

from common.io import read_parquet, write_parquet
from common.paths import RunPaths, require
from common.seeding import derived_rng
from common.tables import included_images
from probing.config import ProbingConfig, SplitSettings
from probing.tasks import TASKS, task_codes

TRAIN, VAL, TEST, EXCLUDED = "train", "val", "test", "excluded"


def run_splits(config: ProbingConfig, paths: RunPaths, logger: logging.Logger) -> None:
    require(paths.manifest)
    images = included_images(read_parquet(paths.manifest)).reset_index(drop=True)
    splits, skipped = build_splits(images, config.splits, config.seed)
    broken = [(rule, ids) for rule, ids in broken_rules(splits, images) if ids]
    if broken:
        raise ValueError("the splits break their rules: " + "; ".join(f"{rule}: {', '.join(ids)}" for rule, ids in broken))
    write_parquet(splits, paths.splits)
    logger.info("%d split rows over %d images | P3 datasets skipped (one class only): %s",
                len(splits), len(images), skipped or "none")


def broken_rules(splits: pd.DataFrame, images: pd.DataFrame) -> list[tuple[str, list[str]]]:
    """Per rule, the splits that break it: a subject on both sides; bona fide or attack missing on a side; P2 test bona fide from
    sensors that saw no such attack; P1 images not tested exactly once (listed as the count)."""
    splits = splits.merge(images[["image_id", "subject", "sensor", "pai", "label"]], on="image_id")
    sides = {TRAIN: "train", VAL: "train", TEST: "test"}
    both_sides, missing_class, stray = [], [], []
    for (protocol, split_id), part in splits.groupby(["protocol", "split_id"], sort=False):
        side = part.role.map(sides)
        if set(part.subject[side == "train"]) & set(part.subject[side == "test"]):
            both_sides.append(f"{protocol} {split_id}")
        if any(set(part.label[side == name]) != {0, 1} for name in ("train", "test")):
            missing_class.append(f"{protocol} {split_id}")
        if protocol == "P2":
            test = part[part.role == TEST]
            if ((test.label == 0) & ~test.sensor.isin(set(part.sensor[part.pai == split_id]))).any():
                stray.append(str(split_id))
    tested = splits[(splits.protocol == "P1") & (splits.role == TEST)].image_id
    untested = int(tested.duplicated().sum() + len(images) - tested.nunique())
    return [("subject on both sides of a split", both_sides), ("bona fide or attack missing on a side", missing_class),
            ("P2 test bona fide from sensors that saw no such attack", stray),
            ("P1 images not tested exactly once", [str(untested)] if untested else [])]


def build_splits(images: pd.DataFrame, settings: SplitSettings, seed: int) -> tuple[pd.DataFrame, list[str]]:
    """Every split of every protocol for the included images, and the datasets P3 had to skip."""
    parts = []
    for split_id, test in p1_folds(images, settings.p1_folds, seed).items():
        parts.append(assign_roles(images, "P1", split_id, test, ~test, settings, seed))
    for pai in sorted(images.pai[images.label == 1].unique()):
        test, train = p2_masks(images, pai, settings.p2_bona_fide_test_share, seed)
        parts.append(assign_roles(images, "P2", pai, test, train, settings, seed))
    skipped = []
    for dataset in sorted(images.dataset.unique()):
        test = (images.dataset == dataset).to_numpy()
        if images.label[test].nunique() < 2:
            skipped.append(dataset)
            continue
        parts.append(assign_roles(images, "P3", dataset, test, ~test, settings, seed))
    return pd.concat(parts, ignore_index=True), skipped


def p1_folds(images: pd.DataFrame, n_folds: int, seed: int) -> dict[str, np.ndarray]:
    """Test mask of each fold. Largest subjects first, each to the fold holding the fewest images of its majority class."""
    rng = derived_rng(seed, "p1")
    sizes = images.groupby(["subject", "label"]).size().unstack(fill_value=0).reindex(columns=[0, 1], fill_value=0)
    sizes = sizes.iloc[rng.permutation(len(sizes))]
    sizes = sizes.iloc[np.argsort(-sizes.sum(axis=1).to_numpy(), kind="stable")]
    class_images = np.zeros((n_folds, 2), dtype=np.int64)
    fold_of = {}
    for subject, (bona_fide, attack) in zip(sizes.index, sizes.to_numpy()):
        majority = int(attack > bona_fide)
        fold = min(range(n_folds), key=lambda k: (class_images[k, majority], class_images[k].sum()))
        class_images[fold] += (bona_fide, attack)
        fold_of[subject] = fold
    fold = images.subject.map(fold_of).to_numpy()
    return {f"fold_{k}": fold == k for k in range(n_folds)}


def p2_masks(images: pd.DataFrame, pai: str, test_share: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Test and training masks when attack type pai is held out.

    Test: every image of pai, and the bona fide images, on the sensors where pai occurs, of a seeded share of the
    bona fide subjects seen there. Training: everything else whose subject is not a test subject.
    """
    attack = (images.pai == pai).to_numpy()
    on_sensors = images.sensor.isin(images.sensor[attack]).to_numpy()
    bona_fide_here = (images.label == 0).to_numpy() & on_sensors
    subjects = np.sort(images.subject[bona_fide_here].unique())
    chosen = derived_rng(seed, "p2", pai).permutation(subjects)[: round(test_share * len(subjects))]
    test = attack | (bona_fide_here & images.subject.isin(chosen).to_numpy())
    test_subjects = images.subject[test].unique()
    train = ~images.subject.isin(test_subjects).to_numpy() & ~attack
    return test, train


def assign_roles(images: pd.DataFrame, protocol: str, split_id: str, test: np.ndarray, train: np.ndarray,
                 settings: SplitSettings, seed: int) -> pd.DataFrame:
    """Rows of one split: train, val (a subject-grouped share of the training side), test, excluded; plus shuffled labels."""
    rng = derived_rng(seed, "val", protocol, split_id)
    train_subjects = np.sort(images.subject[train].unique())
    val_subjects = rng.permutation(train_subjects)[: round(settings.mlp_val_share * len(train_subjects))]
    role = np.full(len(images), EXCLUDED, dtype=object)
    role[train] = np.where(images.subject[train].isin(val_subjects), VAL, TRAIN)
    role[test] = TEST
    split = pd.DataFrame({"image_id": images.image_id, "protocol": protocol, "split_id": split_id, "role": role})
    for task in TASKS:
        split[f"shuffle_{task}"] = shuffled_labels(images, task, train, derived_rng(seed, "shuffle", protocol, split_id, task))
    return split


def shuffled_labels(images: pd.DataFrame, task: str, train: np.ndarray, rng: np.random.Generator) -> pd.Series:
    """Subject-level label shuffle of the training side.

    Subjects in random order each take one label; classes are filled in turn up to their true image counts,
    so class proportions are kept and no subject's images are split across labels.
    """
    codes = task_codes(images, task)
    usable = train & codes.notna().to_numpy()
    counts = images[usable].groupby("subject").size()
    counts = counts.iloc[rng.permutation(len(counts))]
    class_sizes = np.bincount(codes[usable].astype(int))
    starts = np.cumsum(counts.to_numpy()) - counts.to_numpy()
    new_code = np.searchsorted(np.cumsum(class_sizes), starts, side="right")
    labels = images.subject[usable].map(pd.Series(new_code, index=counts.index))
    return labels.reindex(images.index).astype("Int16")
