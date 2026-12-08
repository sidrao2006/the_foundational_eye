"""H1-H3, decided from the saved bootstrap resamples. The first level in bootstrap.levels (per image) decides; the others are reported beside it."""

import logging

import numpy as np
import pandas as pd

from analysis.config import AnalysisConfig
from common.io import read_parquet, write_parquet
from common.paths import RunPaths, require

PROTOCOL_SET = {"P1": "pooled", "P2": "mean", "P3": "mean"}
POOLED_READOUTS = ("cls", "mean", "patches")


class Vectors:
    """D-EER resample vectors of the study's main fits, looked up by model, readout, protocol and level (row 0 is the original sample)."""

    def __init__(self, resamples: pd.DataFrame, probe: str):
        main = resamples[(resamples.task == "pad") & (resamples.subset == "all") & (resamples.probe == probe) & (resamples.metric == "d_eer")
                         & (resamples.control == "real") & (resamples.block >= 0)]
        self.table = {(r.model, r.readout, r.protocol, r.ci_level, r.block): r.values for r in main.itertuples()
                      if r.test_set == PROTOCOL_SET[r.protocol]}

    def blocks(self, model: str, readout: str, protocol: str, level: str) -> list[int]:
        return sorted(key[4] for key in self.table if key[:4] == (model, readout, protocol, level))

    def best(self, model: str, readout: str, protocol: str, level: str) -> int | None:
        """The block with the lowest D-EER on the original sample."""
        blocks = self.blocks(model, readout, protocol, level)
        return min(blocks, key=lambda b: self.table[(model, readout, protocol, level, b)][0]) if blocks else None

    def get(self, model: str, readout: str, protocol: str, level: str, block: int) -> np.ndarray:
        return self.table[(model, readout, protocol, level, block)]


def paired_row(hypothesis: str, model: str, readout: str, protocol: str, level: str, block_a: int, block_b: int,
               worse: np.ndarray, better: np.ndarray, ci_level: float, min_gap: float) -> dict:
    """worse - better is expected to be positive. The row's diff is better - worse, so a pass has the upper bound below zero."""
    diff = better - worse
    tail = 100 * (1 - ci_level) / 2
    low, high = np.nanpercentile(diff[1:], [tail, 100 - tail])
    return {"hypothesis": hypothesis, "model": model, "readout": readout, "protocol": protocol, "block_a": block_a, "block_b": block_b,
            "diff": float(diff[0]), "ci_low": float(low), "ci_high": float(high), "ci_level": level,
            "passed": bool(high < 0 and -diff[0] >= min_gap)}


def h1_rows(vectors: Vectors, config: AnalysisConfig) -> list[dict]:
    """Best block against final block, per model, readout, protocol and level."""
    rows = []
    for level in config.bootstrap.levels:
        for model in config.models:
            for readout in POOLED_READOUTS:
                for protocol in PROTOCOL_SET:
                    best = vectors.best(model, readout, protocol, level)
                    if best is None:
                        continue
                    final = vectors.blocks(model, readout, protocol, level)[-1]
                    rows.append(paired_row("H1", model, readout, protocol, level, best, final,
                                           vectors.get(model, readout, protocol, level, final), vectors.get(model, readout, protocol, level, best),
                                           config.bootstrap.level, config.hypotheses.min_gap))
    return rows


def h2_rows(vectors: Vectors, config: AnalysisConfig) -> list[dict]:
    """Best block of mean patch and of all patches against the best block of CLS, on the same resamples."""
    rows = []
    for level in config.bootstrap.levels:
        for model in config.models:
            for readout in ("mean", "patches"):
                for protocol in PROTOCOL_SET:
                    best, best_cls = vectors.best(model, readout, protocol, level), vectors.best(model, "cls", protocol, level)
                    if best is None or best_cls is None:
                        continue
                    rows.append(paired_row("H2", model, readout, protocol, level, best, best_cls,
                                           vectors.get(model, "cls", protocol, level, best_cls), vectors.get(model, readout, protocol, level, best),
                                           config.bootstrap.level, config.hypotheses.min_gap))
    return rows


def h3_rows(metrics: pd.DataFrame, config: AnalysisConfig) -> list[dict]:
    """Balanced accuracy of the sensor and dataset probes against the label-shuffle fit at the same block."""
    main = metrics[(metrics.protocol == "P1") & (metrics.subset == "all") & (metrics.probe == config.hypotheses.probe)
                   & (metrics.metric == "balanced_accuracy") & metrics.task.isin(["sensor", "dataset"]) & (metrics.block >= 0)
                   & metrics.readout.isin(["cls", "mean"])]
    shuffle = main[main.control == "shuffle"].set_index(["model", "block", "readout", "task"]).value
    rows = []
    for r in main[main.control == "real"].itertuples():
        reference = shuffle.get((r.model, r.block, r.readout, r.task))
        if reference is None:
            continue
        rows.append({"hypothesis": "H3", "model": r.model, "readout": r.readout, "protocol": r.task, "block_a": r.block, "block_b": r.block,
                     "diff": r.value - reference, "ci_low": r.ci_low, "ci_high": r.ci_high, "ci_level": r.ci_level,
                     "passed": bool(r.ci_low > reference)})
    return rows


def summarise(rows: pd.DataFrame, config: AnalysisConfig) -> pd.DataFrame:
    """One line per hypothesis and readout: whether it holds by the rule in the plan, and what supports or breaks it."""
    primary = rows[rows.ci_level == config.bootstrap.levels[0]]
    lines = []
    for readout in POOLED_READOUTS:
        part = primary[(primary.hypothesis == "H1") & (primary.readout == readout)]
        if len(part):
            passing = part[part.passed]
            lines.append({"hypothesis": "H1", "readout": readout, "holds": bool(len(passing)),
                          "detail": "; ".join(f"{r.model} {r.protocol} b{r.block_a}" for r in passing.itertuples()) or "no model and protocol passes"})
    for readout in ("mean", "patches"):
        part = primary[(primary.hypothesis == "H2") & (primary.readout == readout)]
        if len(part):
            passing = part[part.passed]
            lines.append({"hypothesis": "H2", "readout": readout, "holds": bool(len(passing)),
                          "detail": "; ".join(f"{r.model} {r.protocol} b{r.block_a} vs cls b{r.block_b}" for r in passing.itertuples())
                                    or "no model and protocol passes"})
    for readout in ("cls", "mean"):
        part = primary[(primary.hypothesis == "H3") & (primary.readout == readout)]
        if len(part):
            failing = part[~part.passed]
            lines.append({"hypothesis": "H3", "readout": readout, "holds": bool(failing.empty),
                          "detail": "every block of every model passes both tasks" if failing.empty
                                    else "failing: " + "; ".join(f"{r.model} {r.protocol} b{r.block_a}" for r in failing.itertuples())})
    return pd.DataFrame(lines)


def run_hypotheses(config: AnalysisConfig, paths: RunPaths, logger: logging.Logger) -> None:
    require(paths.analysis / "metrics.parquet", paths.analysis / "resamples.parquet")
    resamples, metrics = read_parquet(paths.analysis / "resamples.parquet"), read_parquet(paths.analysis / "metrics.parquet")
    vectors = Vectors(resamples, config.hypotheses.probe)
    rows = pd.DataFrame(h1_rows(vectors, config) + h2_rows(vectors, config) + h3_rows(metrics, config))
    write_parquet(rows, paths.analysis / "hypotheses.parquet")
    summary = summarise(rows, config)
    write_parquet(summary, paths.analysis / "hypothesis_summary.parquet")
    for line in summary.itertuples():
        logger.info("%s %-8s holds=%s | %s", line.hypothesis, line.readout, line.holds, line.detail)
