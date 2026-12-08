# checks

Separate from the study packages; it reads what they wrote and decides whether the next stage may be trusted.
Run: `python checks/run.py` with one stage in `steps:` at a time. Each check writes a record under `runs/<run>/checks/`
and the process exits non-zero if a check fails.

| Step | What it checks |
|---|---|
| `unit` | the pytest suite in `checks/unit/` (synthetic data, one or two images each) |
| `manifest` | required fields, labels in {0,1}, unique ids, no shared SHA-256 among kept images; reports unmatched files and duplicates |
| `qc` | contact sheets per dataset × sensor × PAI cell in `qc/`, with pupil and iris circles and crop box drawn, failures added with a red frame. Written on the computer holding the data; look at them yourself. The check records counts only (`checks/qc.parquet`) |
| (script) `python -m checks.compare_circle_weights <manifest>` | numbers-only comparison of two circle-network checkpoints on the same images: failures under the rule, and radius and centre differences |
| `splits` | every subject on one side of every split, class balance of folds, held-out PAI/dataset absent from training |
| `hooks` | each model's adapter against the library's own intermediate outputs (checks 1a–1h, 2, 3); a model's hook checks run before its main run |
| `resources` | projected disk and GPU memory per model against what is free |
| `smoke` | a short real run (stratified images), then the same run stopped and resumed; the two must be identical |

`hooks`, `resources` and `smoke` need the GPU workstation for the large models; the first two also run on a laptop CPU for
base-size models (`resources` correctly fails the GPU-memory line without a GPU).

Unit tests live in `checks/unit/`; `toy_data.py` builds the small fake datasets they use.
