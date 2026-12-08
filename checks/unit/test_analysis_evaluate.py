import logging

import numpy as np

from analysis.config import AnalysisConfig, BootstrapSettings, HypothesisSettings
from analysis.evaluate import run_metrics
from checks.unit.test_run_model import tiny_config, tiny_run
from common.io import read_parquet
from probing.run_model import load_problem, main_run, run_model


def analysis_config(tmp_path) -> AnalysisConfig:
    return AnalysisConfig(run_name="t", runs_root=tmp_path, seed=0, steps=("metrics",), models=("tiny",),
                          bootstrap=BootstrapSettings(20, 0.95, ("image", "subject")),
                          hypotheses=HypothesisSettings(0.02, "logreg", ()), colours={"tiny": "#000000", "shuffle": "#000000"})


def test_metrics_cover_every_protocol_with_intervals_and_keep_protocol_vectors(tmp_path):
    config, logger, paths = tiny_config(tmp_path), logging.getLogger("t"), tiny_run(tmp_path)
    run_model("tiny", config.models["tiny"], main_run(paths, "tiny", 1.25), load_problem(paths), config, logger)
    run_metrics(analysis_config(tmp_path), paths, logger)
    metrics = read_parquet(paths.analysis / "metrics.parquet")
    pad = metrics[(metrics.task == "pad") & (metrics.metric == "d_eer") & (metrics.control == "real") & (metrics.probe == "logreg")
                  & (metrics.readout == "cls") & (metrics.subset == "all") & (metrics.block == 12)]
    assert {"P1", "P2", "P3"} == set(pad.protocol) and {"pooled", "mean"} <= set(pad.test_set) and {"image", "subject"} == set(pad.ci_level)
    row = pad[(pad.protocol == "P1") & (pad.ci_level == "image")].iloc[0]
    assert 0 <= row.ci_low <= row.ci_high <= 1
    shuffled = metrics[(metrics.control == "shuffle") & (metrics.task == "sensor")]
    assert len(shuffled) and shuffled.ci_low.isna().all() and set(shuffled.ci_level) == {"none"}
    assert {"balanced_accuracy", "bpcer_at_apcer_5", "apcer_worst_pai_at_0.5"} <= set(metrics.metric)
    vectors = read_parquet(paths.analysis / "resamples.parquet")
    assert len(vectors.iloc[0]["values"]) == 21 and set(vectors.test_set) <= {"pooled", "mean"}
    point = vectors[(vectors.block == 12) & (vectors.readout == "cls") & (vectors.protocol == "P1") & (vectors.task == "pad")
                    & (vectors.probe == "logreg") & (vectors.ci_level == "image") & (vectors.control == "real")].iloc[0]
    assert np.isclose(point["values"][0], row.value)


def test_hypothesis_rows_follow_the_pass_rule(tmp_path):
    from analysis.hypotheses import paired_row
    worse = np.concatenate([[0.30], np.full(20, 0.30) + np.linspace(-0.01, 0.01, 20)])
    better = worse - 0.05
    row = paired_row("H1", "m", "cls", "P1", "image", 3, 12, worse, better, 0.95, 0.02)
    assert row["passed"] and np.isclose(row["diff"], -0.05) and row["ci_high"] < 0
    assert not paired_row("H1", "m", "cls", "P1", "image", 3, 12, worse, worse - 0.01, 0.95, 0.02)["passed"]      # gap below 2 points
    assert not paired_row("H1", "m", "cls", "P1", "image", 3, 12, worse, worse + 0.01 * np.ones(21), 0.95, 0.02)["passed"]


def test_hypotheses_run_on_the_tiny_study(tmp_path):
    from analysis.hypotheses import run_hypotheses
    config, logger, paths = tiny_config(tmp_path), logging.getLogger("t"), tiny_run(tmp_path)
    run_model("tiny", config.models["tiny"], main_run(paths, "tiny", 1.25), load_problem(paths), config, logger)
    analysis = analysis_config(tmp_path)
    run_metrics(analysis, paths, logger)
    run_hypotheses(analysis, paths, logger)
    rows, summary = read_parquet(paths.analysis / "hypotheses.parquet"), read_parquet(paths.analysis / "hypothesis_summary.parquet")
    assert {"H1", "H2", "H3"} == set(rows.hypothesis) and {"H1", "H2", "H3"} == set(summary.hypothesis)
    assert set(rows[rows.hypothesis == "H3"].protocol) == {"sensor", "dataset"}


def test_tables_and_figures_are_written_for_the_tiny_study(tmp_path):
    from analysis.figures import run_figures
    from analysis.hypotheses import run_hypotheses
    from analysis.tables import run_tables
    config, logger, paths = tiny_config(tmp_path), logging.getLogger("t"), tiny_run(tmp_path)
    run_model("tiny", config.models["tiny"], main_run(paths, "tiny", 1.25), load_problem(paths), config, logger)
    analysis = analysis_config(tmp_path)
    run_metrics(analysis, paths, logger)
    run_hypotheses(analysis, paths, logger)
    run_tables(analysis, paths, logger)
    run_figures(analysis, paths, logger)
    assert (paths.tables / "table2_h1_h2.csv").exists() and (paths.tables / "table3_operating_points.csv").exists()
    assert (paths.tables / "supplementary" / "all_metrics.csv").exists() and (paths.tables / "supplementary" / "mlp.csv").exists()
    for name in ("figure2_deer_vs_depth", "figure3_sensor_dataset_vs_depth", "figure4_single_sensor_vs_pooled"):
        assert (paths.figures / f"{name}.pdf").stat().st_size > 0 and (paths.figures / f"{name}.png").stat().st_size > 0
