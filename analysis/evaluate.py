"""Metrics and bootstrap intervals from the saved score tables (metrics.parquet and resamples.parquet). No probe is refitted."""

import logging
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from analysis.bootstrap import Resampler, interval
from analysis.config import AnalysisConfig
from analysis.metrics import FIXED_THRESHOLD, LEVELS, Curves, balanced_accuracy, error_rates_at_threshold
from common.io import read_parquet, write_parquet
from common.paths import RunPaths, require
from common.tables import included_images

GROUP = ["readout", "task", "subset", "probe", "control", "protocol"]
VECTOR_METRICS = ("d_eer", "balanced_accuracy")       # resample vectors kept for the hypothesis tests
PROTOCOL_SETS = ("pooled", "mean")


@dataclass
class Context:
    """What the score tables lack: each image's subject, PAI and single-sensor cell, by manifest row."""
    index: pd.Index
    subject: np.ndarray
    pai: np.ndarray               # PAI number, -1 for bona fide
    pai_names: list[str]
    cell: np.ndarray
    n_classes: dict[str, int]

    @classmethod
    def of(cls, images: pd.DataFrame) -> "Context":
        names = sorted(images.pai[images.label == 1].unique())
        pai = images.pai.map({name: number for number, name in enumerate(names)}).where(images.label == 1, -1).to_numpy()
        return cls(pd.Index(images.image_id), images.subject.to_numpy(), pai.astype(np.int64), names,
                   images.single_sensor_cell.to_numpy(), {"sensor": images.sensor.nunique(), "dataset": images.dataset.nunique()})


def result_folders(config: AnalysisConfig, paths: RunPaths) -> Iterator[tuple[str, Path]]:
    """Every folder of block results: the study models, then whatever optional runs exist."""
    for model in config.models:
        if paths.results(model).exists():
            yield model, paths.results(model)
    if paths.metadata_results.exists():
        yield "metadata", paths.metadata_results
    for crop in sorted((paths.root / "ablation").glob("crop_*")):
        for folder in sorted((crop / "results").glob("*")):
            yield f"{folder.name}@{crop.name}", folder
    for folder in sorted((paths.root / "post_attention").glob("*/results")):
        yield f"{folder.parent.name}@post_attention", folder


def block_scores(folder: Path, context: Context) -> Iterator[tuple[int, pd.DataFrame]]:
    """Each block's score table with a manifest row number per score row."""
    for path in sorted(folder.glob("block_*/scores.parquet"), key=lambda p: int(p.parent.name.split("_")[1])):
        frame = read_parquet(path)
        categories = context.index.get_indexer(frame.image_id.cat.categories.astype(str))
        frame["position"] = categories[frame.image_id.cat.codes.to_numpy()]
        yield int(frame.block.iloc[0]), frame.drop(columns="image_id")


def test_sets(group: pd.DataFrame, protocol: str, subset: str, context: Context) -> dict[str, np.ndarray]:
    """Row numbers of each test set: P1 folds pooled (each image once) and, for single-sensor PAD, each cell alone; one set per held-out PAI or dataset otherwise."""
    if protocol == "P1":
        sets = {"pooled": np.arange(len(group))}
        if subset == "single_sensor":
            cells = context.cell[group.position.to_numpy()]
            sets |= {cell: np.flatnonzero(cells == cell) for cell in sorted(set(cells))}
        return sets
    return {str(split): rows for split, rows in group.groupby("split_id", observed=True).indices.items()}


def evaluate_set(task: str, rows: pd.DataFrame, context: Context, weights: Tensor, device: torch.device) -> dict[str, Tensor]:
    """Metric vectors (one value per resample, original sample first) of one test set, averaged over probe seeds."""
    per_seed = []
    for _, part in rows.groupby("seed"):
        part = part.sort_values("position")
        true = torch.from_numpy(part.true.to_numpy().astype(np.int64)).to(device)
        if task == "pad":
            score = torch.from_numpy(part.score.to_numpy().astype(np.float64)).to(device)
            pai = torch.from_numpy(context.pai[part.position.to_numpy()]).to(device)
            curves = Curves(score, true, weights)
            bpcer, apcer, worst = error_rates_at_threshold(score, true, pai, len(context.pai_names), weights)
            metrics = {"d_eer": curves.d_eer(), **{f"bpcer_at_apcer_{round(100 * level)}": curves.bpcer_at_apcer(level) for level in LEVELS},
                       f"bpcer_at_{FIXED_THRESHOLD}": bpcer, f"apcer_worst_pai_at_{FIXED_THRESHOLD}": worst}
            metrics |= {f"apcer_at_{FIXED_THRESHOLD}:{name}": apcer[:, number] for number, name in enumerate(context.pai_names)}
        else:
            predicted = torch.from_numpy(part.pred.to_numpy().astype(np.int64)).to(device)
            metrics = {"balanced_accuracy": balanced_accuracy(true, predicted, context.n_classes[task], weights)}
        per_seed.append(metrics)
    return {name: torch.stack([m[name] for m in per_seed]).nanmean(0) for name in per_seed[0]}


def run_metrics(config: AnalysisConfig, paths: RunPaths, logger: logging.Logger) -> None:
    require(paths.manifest)
    images = included_images(read_parquet(paths.manifest)).reset_index(drop=True)
    context = Context.of(images)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resampler = Resampler(config.bootstrap.n_resamples, config.seed, device)
    rows, vectors, seen = [], [], {}
    for model, folder in result_folders(config, paths):
        for block, scores in block_scores(folder, context):
            for keys, group in scores.groupby(GROUP, observed=True):
                meta = dict(zip(GROUP, keys))
                sets = test_sets(group, meta["protocol"], meta["subset"], context)
                for level in config.bootstrap.levels:
                    resampled = meta["control"] == "real"
                    per_set = {}
                    for name, selected in sets.items():
                        part = group.iloc[selected]
                        weights = set_weights(resampler, meta, name, level, part, images, context, seen, logger, resampled)
                        per_set[name] = evaluate_set(meta["task"], part, context, weights, device)
                    if meta["protocol"] != "P1":
                        per_set["mean"] = {metric: torch.stack([m[metric] for m in per_set.values()]).nanmean(0)
                                           for metric in next(iter(per_set.values())) if ":" not in metric}
                    for name, metrics in per_set.items():
                        for metric, vector in metrics.items():
                            point = float(vector[0])
                            if np.isnan(point):
                                continue
                            low, high = interval(vector, config.bootstrap.level) if resampled else (np.nan, np.nan)
                            rows.append({"model": model, "block": block, **meta, "test_set": name, "metric": metric, "value": point,
                                         "ci_low": low, "ci_high": high, "ci_level": level if resampled else "none"})
                            if resampled and metric in VECTOR_METRICS and (name in PROTOCOL_SETS):
                                vectors.append({"model": model, "block": block, **meta, "test_set": name, "metric": metric,
                                                "ci_level": level, "values": vector.float().cpu().numpy()})
                    if not resampled:
                        break                                    # shuffle fits need one point estimate, not one per level
            logger.info("%s block %d evaluated", model, block)
    table = pd.DataFrame(rows).drop_duplicates(subset=["model", "block", *GROUP, "test_set", "metric", "ci_level"])
    write_parquet(table, paths.analysis / "metrics.parquet")
    write_parquet(pd.DataFrame(vectors), paths.analysis / "resamples.parquet")
    logger.info("metrics.parquet: %d rows; resamples.parquet: %d vectors", len(table), len(vectors))


def set_weights(resampler: Resampler, meta: dict, test_set: str, level: str, part: pd.DataFrame, images: pd.DataFrame,
                context: Context, seen: dict, logger: logging.Logger, resampled: bool) -> Tensor:
    """Resample weights of a test set, shared by every model, block, readout and probe that tests on the same images."""
    unique = part.drop_duplicates("position").sort_values("position")
    positions = unique.position.to_numpy()
    if not resampled:
        return torch.ones(1, len(positions), device=resampler.device)
    base = (meta["task"], meta["subset"], meta["protocol"], test_set, level)
    digest = zlib.crc32(positions.astype(np.int32).tobytes())
    if seen.setdefault(base, digest) != digest and (base, digest) not in seen:
        seen[(base, digest)] = True
        logger.warning("test set %s holds different images in different fits; those comparisons are not paired", base)
    subjects = context.subject[positions] if level == "subject" else None
    return resampler.weights((*base, digest), positions, unique.true.to_numpy(), subjects)
