"""Figures 2-4 in matplotlib, one fixed colour per model, saved as PDF and PNG in figures/."""

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402

from analysis.config import AnalysisConfig                         # noqa: E402
from analysis.exhibits import MAIN, PROTOCOL_SET, depth_curve, shuffle_curve  # noqa: E402
from common.io import atomic_path, read_parquet                    # noqa: E402
from common.paths import RunPaths, require                         # noqa: E402

READOUTS = ("cls", "mean", "patches")


def save(figure, paths: RunPaths, name: str) -> None:
    for suffix in ("pdf", "png"):
        with atomic_path(paths.figures / f"{name}.{suffix}") as temporary:
            figure.savefig(temporary, format=suffix, dpi=200, bbox_inches="tight")
    plt.close(figure)


def draw(axis, metrics, config: AnalysisConfig, metric: str, conditions: dict, shuffle: dict | None = None, linestyle: str = "-",
         band: bool = True, label: bool = True) -> None:
    """One line per model against relative depth, with its interval band, a marker on the final block and the shuffle curve."""
    for model in config.models:
        curve = depth_curve(metrics, model, metric, config.bootstrap.levels[0], **conditions)
        if curve.empty:
            continue
        colour = config.colours[model]
        axis.plot(curve.depth, curve.value, color=colour, linestyle=linestyle, linewidth=1.3, label=model if label else None)
        if band:
            axis.fill_between(curve.depth, curve.ci_low, curve.ci_high, color=colour, alpha=0.15, linewidth=0)
        axis.plot(curve.depth.iloc[-1], curve.value.iloc[-1], marker="o", color=colour, markersize=4)
        if shuffle is not None:
            control = shuffle_curve(metrics, model, metric, **shuffle)
            axis.plot(control.depth, control.value, color=config.colours["shuffle"], linestyle=":", linewidth=0.8, alpha=0.5)
    axis.set_xlim(0, 1)


def figure2(config: AnalysisConfig, paths: RunPaths, metrics) -> None:
    """D-EER against relative depth: rows are protocols, columns readouts."""
    figure, axes = plt.subplots(3, 3, figsize=(11, 9), sharex=True, sharey="row", squeeze=False)
    for row, protocol in enumerate(PROTOCOL_SET):
        for column, readout in enumerate(READOUTS):
            conditions = {**MAIN, "readout": readout, "protocol": protocol, "test_set": PROTOCOL_SET[protocol]}
            shuffle = {**conditions, "control": "shuffle"}
            draw(axes[row, column], metrics, config, "d_eer", conditions, shuffle)
            axes[row, column].set_title(f"{protocol}, {readout}", fontsize=9)
    for axis in axes[-1]:
        axis.set_xlabel("relative depth (block / L)")
    for axis in axes[:, 0]:
        axis.set_ylabel("D-EER")
    axes[0, 0].legend(fontsize=6, ncol=2, title="dotted: label-shuffle", title_fontsize=6)
    save(figure, paths, "figure2_deer_vs_depth")


def figure3(config: AnalysisConfig, paths: RunPaths, metrics) -> None:
    """Sensor and dataset balanced accuracy against relative depth."""
    figure, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=True, squeeze=False)
    for row, task in enumerate(("sensor", "dataset")):
        for column, readout in enumerate(("cls", "mean")):
            conditions = {"task": task, "subset": "all", "probe": "logreg", "control": "real", "readout": readout, "protocol": "P1", "test_set": "pooled"}
            draw(axes[row, column], metrics, config, "balanced_accuracy", conditions, {**conditions, "control": "shuffle"})
            axes[row, column].set_title(f"{task}, {readout}", fontsize=9)
            axes[row, column].set_ylabel("balanced accuracy")
    for axis in axes[-1]:
        axis.set_xlabel("relative depth (block / L)")
    axes[0, 0].legend(fontsize=6, ncol=2, title="dotted: label-shuffle", title_fontsize=6)
    save(figure, paths, "figure3_sensor_dataset_vs_depth")


def figure4(config: AnalysisConfig, paths: RunPaths, metrics) -> None:
    """Single-sensor PAD (solid, pooled over cells) beside the pooled PAD fit on all data (dashed)."""
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True, sharey=True, squeeze=False)
    for column, readout in enumerate(READOUTS):
        pooled = {**MAIN, "readout": readout, "protocol": "P1", "test_set": "pooled"}
        draw(axes[0, column], metrics, config, "d_eer", pooled, linestyle="--", band=False, label=False)
        draw(axes[0, column], metrics, config, "d_eer", {**pooled, "subset": "single_sensor"}, label=column == 0)
        axes[0, column].set_title(f"{readout}: single-sensor (solid), all data (dashed)", fontsize=8)
        axes[0, column].set_xlabel("relative depth (block / L)")
    axes[0, 0].set_ylabel("D-EER")
    axes[0, 0].legend(fontsize=6, ncol=2)
    save(figure, paths, "figure4_single_sensor_vs_pooled")


def run_figures(config: AnalysisConfig, paths: RunPaths, logger: logging.Logger) -> None:
    require(paths.analysis / "metrics.parquet")
    metrics = read_parquet(paths.analysis / "metrics.parquet")
    for build in (figure2, figure3, figure4):
        build(config, paths, metrics)
    logger.info("figures written to %s (Figure 1 is the pipeline diagram of the study overview and is not generated)", paths.figures)
