"""Tables 1-3 and the supplementary tables, as CSV files in tables/."""

import logging
from pathlib import Path

import pandas as pd

from analysis.config import AnalysisConfig
from analysis.exhibits import MAIN, PROTOCOL_SET, select
from common.io import read_parquet, write_text
from common.paths import RunPaths, require
from common.tables import included_images

READOUTS = ("cls", "mean", "patches")


def write_csv(table: pd.DataFrame, path: Path, index: bool = False) -> None:
    write_text(table.to_csv(index=index, float_format="%.4f"), path)


def table1(paths: RunPaths, manifest: pd.DataFrame) -> None:
    """Dataset overview: the confound table and images per subject from dataprep, and segmentation failures by class and PAI."""
    write_text(paths.confound_table.read_text(), paths.tables / "table1_confound.csv")
    write_text(paths.images_per_subject.read_text(), paths.tables / "table1_images_per_subject.csv")
    if "seg_status" not in manifest:
        return                                                  # preprocess has not run yet
    kept = manifest[manifest.duplicate_of.isna() & (manifest.decode_status == "ok")]
    failed = kept.seg_status != "ok"
    by_pai = kept.assign(failed=failed).groupby(["label", "pai"]).failed.agg(images="size", failed="sum", failure_rate="mean")
    write_csv(by_pai.reset_index(), paths.tables / "table1_segmentation_failures.csv")


def best_and_final(metrics: pd.DataFrame, model: str, readout: str, protocol: str) -> tuple[int, int] | None:
    rows = select(metrics, model=model, readout=readout, protocol=protocol, metric="d_eer", ci_level="image", test_set=PROTOCOL_SET[protocol], **MAIN)
    rows = rows[rows.block >= 0]
    return (int(rows.block[rows.value.idxmin()]), int(rows.block.max())) if len(rows) else None


def table2(paths: RunPaths, metrics: pd.DataFrame, hypotheses: pd.DataFrame, level: str) -> None:
    """H1 and H2 rows: best block, its D-EER, final-block D-EER, paired difference and interval, pass or fail."""
    rows = hypotheses[(hypotheses.ci_level == level) & hypotheses.hypothesis.isin(["H1", "H2"])].copy()
    value = metrics[(metrics.metric == "d_eer") & (metrics.ci_level == level) & (metrics.control == "real") & (metrics.probe == "logreg")
                    & (metrics.task == "pad") & (metrics.subset == "all")].set_index(["model", "readout", "protocol", "block", "test_set"]).value

    def d_eer(model, readout, protocol, block):
        return value.get((model, readout, protocol, block, PROTOCOL_SET[protocol]))

    rows["d_eer_a"] = [d_eer(r.model, r.readout, r.protocol, r.block_a) for r in rows.itertuples()]
    rows["d_eer_b"] = [d_eer(r.model, "cls" if r.hypothesis == "H2" else r.readout, r.protocol, r.block_b) for r in rows.itertuples()]
    rows = rows.rename(columns={"block_a": "best_block", "block_b": "compared_block", "d_eer_a": "d_eer_best", "d_eer_b": "d_eer_compared"})
    rows["compared_with"] = rows.hypothesis.map({"H1": "final block", "H2": "best block of cls"})
    write_csv(rows[["hypothesis", "model", "readout", "protocol", "best_block", "d_eer_best", "compared_with", "compared_block",
                    "d_eer_compared", "diff", "ci_low", "ci_high", "passed"]], paths.tables / "table2_h1_h2.csv")


def table3(paths: RunPaths, metrics: pd.DataFrame, config: AnalysisConfig) -> None:
    """Operating-point errors at the best block (lowest pooled D-EER) beside the final block, per model and readout."""
    names = ("bpcer_at_apcer_5", "bpcer_at_apcer_10", "apcer_worst_pai_at_0.5", "bpcer_at_0.5")
    lines = []
    for model in config.models:
        for readout in READOUTS:
            chosen = best_and_final(metrics, model, readout, "P1")
            if chosen is None:
                continue
            for label, block in zip(("best", "final"), chosen):
                rows = select(metrics, model=model, readout=readout, protocol="P1", block=block, test_set="pooled", ci_level="image",
                              metric=list(names) + ["d_eer"], **MAIN)
                lines.append({"model": model, "readout": readout, "which": label, "block": block,
                              **{r.metric: r.value for r in rows.itertuples()}})
    write_csv(pd.DataFrame(lines), paths.tables / "table3_operating_points.csv")


def supplementary(paths: RunPaths, metrics: pd.DataFrame) -> None:
    """Every per-block number, plus the slices the supplement names."""
    folder = paths.tables / "supplementary"
    write_csv(metrics, folder / "all_metrics.csv")
    slices = {"mlp": metrics.probe == "mlp", "knn": metrics.probe == "knn", "embedding_points": metrics.block == -1,
              "subject_level_intervals": metrics.ci_level == "subject", "random_weights": metrics.model == "random_b16",
              "crop_ablation": metrics.model.str.contains("@crop_"), "metadata_probe": metrics.model == "metadata",
              "post_attention": metrics.model.str.contains("@post_attention")}
    for name, mask in slices.items():
        if mask.any():
            write_csv(metrics[mask], folder / f"{name}.csv")
    measures = [read_parquet(file).assign(model=file.parents[1].name, block=int(file.parent.name.split("_")[1]))
                for file in sorted(paths.root.glob("results/*/block_*/probe_free.parquet"))]
    if measures:
        write_csv(pd.concat(measures, ignore_index=True), folder / "probe_free_R_silhouette.csv")


def run_tables(config: AnalysisConfig, paths: RunPaths, logger: logging.Logger) -> None:
    require(paths.manifest, paths.analysis / "metrics.parquet", paths.analysis / "hypotheses.parquet")
    metrics, hypotheses = read_parquet(paths.analysis / "metrics.parquet"), read_parquet(paths.analysis / "hypotheses.parquet")
    manifest = read_parquet(paths.manifest)
    if paths.confound_table.exists() and paths.images_per_subject.exists():
        table1(paths, manifest)
    table2(paths, metrics, hypotheses, config.bootstrap.levels[0])
    table3(paths, metrics, config)
    supplementary(paths, metrics)
    summary = read_parquet(paths.analysis / "hypothesis_summary.parquet")
    write_csv(summary, paths.tables / "hypothesis_summary.csv")
    logger.info("tables written to %s", paths.tables)
