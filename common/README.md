# common

Plumbing used by every package; no study logic.

| Module | Job |
|---|---|
| `config.py` | loads a package's `config.yaml` into frozen dataclasses, rejects unknown/missing keys, merges `machine.yaml` section by section |
| `paths.py` | `RunPaths`: every output path of a run; `require(...)` stops early with a message when an earlier package has not run |
| `io.py` | atomic parquet/JSON/text/array writes |
| `logging.py` | `start_run`: log file, git commit and package versions at the top of every run |
| `seeding.py` | `seed_everything`, `derived_rng(seed, *names)` |
| `metrics.py` | `d_eer`, `balanced_accuracy` (also used when a probe's C is chosen) |
| `tables.py` | `included_images`: the study's image set |
