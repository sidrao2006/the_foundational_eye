# checks

Separate from the study packages; it reads what they wrote and says whether the next package may be trusted.
Run: `python checks/run.py`. It runs the steps in `checks/config.yaml` and prints one line per check, `ok`, `FAIL` or `info`
(a number that is only reported), to the console and to `runs/<run>/checks/report.txt`. The process exits non-zero if a check fails.
The only other output is the QC contact sheets in `runs/<run>/qc/`; the smoke run uses a temporary folder that is deleted afterwards.

| Step | What it checks |
|---|---|
| `unit` | the pytest suite in `checks/unit/` (synthetic data, one or two images each) |
| `manifest` | required fields, labels in {0,1}, unique ids, no shared SHA-256 among kept images; reports unmatched files and duplicates |
| `qc` | contact sheets per dataset × sensor × PAI cell in `qc/`, with pupil and iris circles and crop box drawn, failures added with a red frame. Written on the computer holding the data; look at them yourself. The report gives counts only |
| `splits` | every subject on one side of every split, both classes on both sides, P1 images tested once. Also enforced when `probing` writes the splits, so the default list leaves it out |
| `hooks` | each model's adapter against the library's own intermediate outputs (checks 1a–1h, 2, 3); a model's hook checks run before its main run |
| `resources` | projected disk and GPU memory per model against what is free |
| `smoke` | a short real run (stratified images), then the same run stopped and resumed; the two must be identical |

`hooks`, `resources` and `smoke` need the GPU workstation for the large models; the first two also run on a laptop CPU for
base-size models (`resources` correctly fails the GPU-memory line without a GPU).

Unit tests live in `checks/unit/`; `toy_data.py` builds the small fake datasets they use.
