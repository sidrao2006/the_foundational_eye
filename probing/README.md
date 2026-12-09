# probing

Reads out every block of ten frozen ViTs with linear and non-linear probes, and writes the scores analysis needs.
Run: `python probing/run.py`. Steps in `config.yaml`: `splits`, `models`; end of study: `crop_ablation`,
`metadata_probe`; optional: `post_attention`.

| Module | Job |
|---|---|
| `tasks.py`, `rows.py` | the three tasks (PAD, sensor, dataset) as class numbers per image; split rows as row numbers |
| `splits.py` | P1 five subject-grouped folds, P2 leave-one-PAI-out, P3 leave-one-dataset-out; roles train/val/test/excluded; label shuffles at subject level |
| `adapters/` | one interface (`base.py`) over timm, open_clip and the DINO hub models; `registry.py` builds one from a `ModelSpec` |
| `loader.py`, `buffer.py`, `features.py` | crop batches; the two-file rolling block buffer; CLS, mean-patch and all-patch readouts after the final norm |
| `probes/` | logistic probe, MLP, k-NN and probe-free measures, choice of C |
| `jobs.py` | every probe job of one block |
| `run_model.py` | the rolling pass of one model: weights pin, resume, per-block results |
| `metadata.py` | PAD from manifest columns only (size, iris radius, intensity, sharpness, format, JPEG quality) |
| `weights.py` | SHA-256 of the loaded weights (or of the untrained state) |

## Outputs (per model, under `results/<model>/`)

`block_<l>/scores.parquet` (one row per test image per fit), `fits.parquet`, `probe_free.parquet`; `tuning.parquet`;
`state.json`. Block −1 is the model's projected embedding, where it has one. `features/<model>/cls.npy`, `mean.npy`
keep the pooled readouts of every block; the large block buffer is deleted as the run advances.

## Resuming

A stopped run continues at the next block; `state.json` records the weights hash and the number of images, and a
mismatch stops the run. A block counts as done only after all its files are written.

## Weights

Pins are in `config.yaml` (`sha256`). A pin mismatch stops the run and prints both hashes. A model without a pin
runs with a warning that shows its hash. `random_b16` is pinned to the hash of its seeded untrained state.
`mae_b16` and `dinov3_l16` name a `url` beside their `weights` path: the run downloads the file when it is missing and keeps it only if its hash matches the pin.
`dinov3_b16` has no public link; put the file at its `weights` path yourself (`docs/RUNBOOK.md`). The DINOv3 code is the submodule `third_party/dinov3`, pinned to a commit.

## Tests

`test_splits`, `test_logreg`, `test_probes`, `test_rolling`, `test_run_model` (full run, stop-and-resume equality,
post-attention run), `test_metadata`, `test_hooks`, `test_weight_download`. They use a tiny random ViT and 24 synthetic images.
