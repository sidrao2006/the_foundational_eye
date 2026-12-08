"""Shared lookups for the tables and figures."""

import pandas as pd

MAIN = {"task": "pad", "subset": "all", "probe": "logreg", "control": "real"}
PROTOCOL_SET = {"P1": "pooled", "P2": "mean", "P3": "mean"}


def select(metrics: pd.DataFrame, **conditions) -> pd.DataFrame:
    """Rows matching every column = value (a list or tuple matches any of its values)."""
    keep = pd.Series(True, index=metrics.index)
    for column, value in conditions.items():
        keep &= metrics[column].isin(value) if isinstance(value, (list, tuple, set)) else metrics[column] == value
    return metrics[keep]


def depth_curve(metrics: pd.DataFrame, model: str, metric: str, level: str = "image", **conditions) -> pd.DataFrame:
    """One model's metric by block (blocks 0 ... L) with relative depth block / L."""
    rows = select(metrics, model=model, metric=metric, ci_level=level, **conditions)
    rows = rows[rows.block >= 0].sort_values("block")
    return rows.assign(depth=rows.block / metrics[(metrics.model == model) & (metrics.block >= 0)].block.max())


def shuffle_curve(metrics: pd.DataFrame, model: str, metric: str, **conditions) -> pd.DataFrame:
    """The label-shuffle fit's metric by block; it carries no interval."""
    rows = select(metrics, model=model, metric=metric, ci_level="none", **conditions)
    rows = rows[rows.block >= 0].sort_values("block")
    return rows.assign(depth=rows.block / metrics[(metrics.model == model) & (metrics.block >= 0)].block.max())
