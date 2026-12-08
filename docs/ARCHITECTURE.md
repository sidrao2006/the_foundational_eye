# Architecture

Four runnable packages, one shared library and one checks package. A package is configured only by its own
`config.yaml` (plus `machine.yaml` for what differs per computer) and run with `python <package>/run.py`.
Packages never import each other's code to exchange results: they exchange **files** under `runs_root/run_name`.

```
dataprep ──manifest.parquet──▶ preprocess ──crops/1.25/*.png, manifest columns──▶ probing ──results/<model>/block_<l>/*.parquet──▶ analysis
                                                       ▲                                   │
                                                  checks (unit, manifest, qc, splits, hooks, resources, smoke)  ─ reads everything, changes nothing
```

## The three tables that carry everything

| Table | Written by | One row per | Read by |
|---|---|---|---|
| `manifest.parquet` | dataprep (columns grow in preprocess) | image | everything |
| `splits.parquet` | probing `splits` | image × split (protocol, split_id, role, label shuffles) | probing, checks, analysis (via manifest order) |
| `results/<model>/block_<l>/scores.parquet` | probing | test image × fit | analysis |

Everything else (fits, tuning, probe-free measures, sanity records, metrics, hypotheses) is derived from these.
`included_images(manifest)` (common/tables.py) is the single definition of which images the study uses: first copy,
decoded as NIR greyscale, good segmentation.

## Packages

| Package | Question it answers | Entry points (steps) |
|---|---|---|
| `common` | shared plumbing: config loading, run paths, atomic writes, seeds, D-EER | – |
| `dataprep` | what is on disk, and which image is what | `explore`, `manifest`, `characterise` |
| `preprocess` | the 224 px iris crop every model sees | `crops`, `ablation_crops` |
| `probing` | how well can each block of each frozen model be read out | `splits`, `models`, `crop_ablation`, `metadata_probe`, `post_attention` |
| `analysis` | what the saved scores say, with intervals and the H1–H3 decisions | `metrics`, `hypotheses`, `tables`, `figures` |
| `checks` | is each stage correct before the next one is trusted | `unit`, `manifest`, `qc`, `splits`, `hooks`, `resources`, `smoke` |

## probing in one page

```
config ─▶ run.py ─▶ run_models ─▶ run_model(key, spec, run, problem)       one rolling pass per model
                                    │ build_adapter(spec)                  adapters/: timm_vit, open_clip_vit, dino_hub
                                    │ check_weights (sha256 pin)
                                    └ for block in 0..L:
                                        write_block      buffer.py    block l tokens to disk from block l-1 (two files at most)
                                        read_readouts    features.py  cls, mean, patches after the model's final norm
                                        run_jobs         jobs.py      every probe job of this block
                                        save_block       run_model.py scores/fits/probe_free/tuning parquet; state.json
```

* **Adapter** (`adapters/base.py`): `embed`, `block(i)`, `block_post_attn(i)`, `final_norm`, `embedding`. The rolling
  engine, probes and hook checks only ever see this interface. Each adapter is verified bit-exact (difference 0.0)
  against the library's own intermediate outputs (checks `hooks`).
* **Jobs** (`jobs.py`): per readout, a logistic PAD probe on all splits (C chosen on the P1 folds), single-sensor PAD
  on the P1 folds, the MLP on the readouts listed, then for pooled readouts the sensor and dataset probes, k-NN and
  the probe-free measures. Every logistic fit has a label-shuffled twin.
* **Probes** (`probes/`): `logreg.py` (L-BFGS, balanced class weights, standardisation folded in, chunked loss),
  `mlp.py`, `probe_free.py`, `tuning.py` (choose C by out-of-fold D-EER or balanced accuracy).
* **Resume**: `results/<model>/state.json` holds `last_done_block`, the weights hash and the image count. A run on
  other weights or other images refuses to continue an old state.

## analysis in one page

`analysis` reads only saved scores. It never refits a probe.

```
evaluate.py   scores → metrics.parquet (value, 95 % interval per image and per subject) + resamples.parquet (vectors)
  metrics.py    weighted APCER/BPCER curves, D-EER, BPCER at APCER 5/10 %, fixed-threshold rates, balanced accuracy
  bootstrap.py  resample weights drawn once per test set (so all models are paired) and reused
hypotheses.py H1, H2 (paired differences on the same resamples), H3 (balanced accuracy against the label-shuffle fit)
tables.py     Table 1, 2, 3 and the supplement (CSV)
figures.py    Figures 2, 3, 4 (PDF and PNG)
```

A bootstrap resample is a vector of weights (how often each test image appears). All 1,000 resamples are evaluated at
once on the GPU: sort the scores once, take cumulative weights, read APCER and BPCER at every threshold.
Row 0 of every weight matrix is all ones, so the point estimate and the intervals come from the same code path.

## File layout of a run

```
runs_root/run_name/
  explore/  manifest.parquet  confound_table.csv  images_per_subject.csv        dataprep
  crops/1.25/<dataset>/<image_id>.png   crops/1.0, crops/1.5 (end of study)    preprocess
  splits.parquet                                                              probing splits
  features/<model>/{index.parquet, cls.npy, mean.npy, embed.npy, buffer/}     probing (buffer is temporary)
  results/<model>/{state.json, tuning.parquet, block_<l>/{scores,fits,probe_free}.parquet}   (block_-1 = embedding point)
  results/metadata/  ablation/crop_<f>/results/<model>/  post_attention/<model>/{features,results}/
  sanity/<model>.parquet  checks/*.parquet  qc/*.png                          checks
  analysis/{metrics,resamples,hypotheses,hypothesis_summary}.parquet  tables/  figures/
  logs/
```

## Conventions

* No command-line arguments; no hidden state outside the run folder.
* Every file is written atomically (temp file, then rename), so an interrupted run never leaves a half-written table.
* Every random choice derives from `seed` through `derived_rng(seed, *names)`; nothing uses a global generator.
* One tolerance per kind of check, stated in `checks/config.yaml`.
* Code comments say why, not what; a docstring says what a function returns and what it assumes.
