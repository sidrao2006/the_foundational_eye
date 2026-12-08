# analysis

Summarises saved scores into metrics with bootstrap intervals, decides H1–H3, and builds the tables and figures.
It never refits a probe. Run: `python analysis/run.py`; steps `metrics`, `hypotheses`, `tables`, `figures`.

| Module | Job |
|---|---|
| `metrics.py` | weighted curves for many resamples at once: D-EER, BPCER at APCER 5 % and 10 %, APCER per PAI and BPCER at 0.5, balanced accuracy |
| `bootstrap.py` | resample weights per test set, drawn once and reused (all comparisons are paired); percentile intervals |
| `evaluate.py` | runs every fit group through the metrics → `analysis/metrics.parquet`, `resamples.parquet` |
| `hypotheses.py` | H1, H2, H3 → `hypotheses.parquet` and a one-line-per-hypothesis `hypothesis_summary.parquet` |
| `tables.py` | `tables/`: Table 1 (dataset), Table 2 (H1/H2), Table 3 (operating points), `supplementary/` |
| `figures.py` | `figures/`: Figure 2 (D-EER vs depth), Figure 3 (sensor and dataset vs depth), Figure 4 (single-sensor vs pooled) |

## Test sets

* P1: the five folds pooled (each image once). Single-sensor PAD: pooled over cells, and each cell alone.
* P2 and P3: each held-out PAI or dataset is its own test set; the protocol figure is their mean, recomputed inside
  every resample. MLP metrics are averaged over the five seeds inside every resample.

## Intervals

1,000 resamples (config). Per image (primary): bona fide and attack images resampled separately. Per subject
(secondary): subjects resampled, each bringing all its test images. Both are in `metrics.parquet` (`ci_level`).
The test set's images must be identical in every model; if they are not, a warning says which comparison is unpaired.

## Hypotheses

* **H1** (per readout): best block (lowest D-EER) against the final block, paired on the same resamples.
* **H2**: best block of mean-patch, and of all patches, against the best block of CLS.
* **H3**: balanced accuracy of the sensor and dataset probes (CLS and mean) against the label-shuffle fit, every block.

Pass rule for H1 and H2: upper bound of the paired difference below zero and a point gap of at least 2 percentage points.

## Tests

`test_analysis_metrics` (weighted D-EER equals the reference on the original and on a replicated sample; resampler
structure and pairing) and `test_analysis_evaluate` (tiny study end to end: metrics, hypotheses, tables, figures).
