# Iris PAD layer-wise probing study

Code for the study described in the *Study Overview* and *Implementation Plan* (claude.ai doc).
Four runnable packages (`dataprep`, `preprocess`, `probing`, `analysis`), a shared library (`common`)
and a separate `checks` package. Each package is configured only by its own `config.yaml` and run with
`python <package>/run.py` (no arguments). Packages talk only through files under `runs_root/run_name`.

## Setup (once per computer)

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # on the GPU workstation, first install torch and torchvision from the CUDA 13.0 index (below)
pip install -e .                    # makes common, checks, ... importable from every run.py
cp machine.example.yaml machine.yaml   # then edit: what differs on this computer (runs_root)
```

`requirements.txt` pins every package; it was tested on Python 3.14. On the workstation (CUDA 13.0) install the CUDA build of
torch and torchvision first; 2.14.1 is the newest torch with a CUDA 13.0 build for Python 3.14 (2.15 ships CUDA 13.2 only):

```
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
```

Another driver needs another index (`nvidia-smi` shows the supported CUDA version).

## Check the setup

```
python checks/run.py        # steps: [unit] in checks/config.yaml; writes runs/<run_name>/checks/unit.txt
```

The first lines of the console output (and `logs/checks_<time>.log`) show the git commit, installed package
versions and whether a GPU is visible.

## Configuration

- `<package>/config.yaml` is tracked and identical on every computer.
- `machine.yaml` (git-ignored, copy of `machine.example.yaml`) holds what differs per computer: `runs_root`,
  plus an optional section named after a package for package-specific overrides.
- Unknown, missing or wrongly typed keys stop the run before anything is computed.

## Packages and state

| Package | State |
|---|---|
| `common` | built, unit-tested |
| `dataprep` | built; explore, manifest and characterise run on the real data (see `dataprep/README.md`) |
| `preprocess` | built; run on a small real sample (see `preprocess/README.md`) |
| `probing` | built; verified on a synthetic tiny model and hook-checked on real crops; GPU run pending (`probing/README.md`) |
| `analysis` | built; verified end to end on a synthetic tiny study (`analysis/README.md`) |
| `checks` | unit, manifest, qc, splits, hooks, resources, smoke built (`checks/README.md`); GPU stages pending |

See `docs/ARCHITECTURE.md` (how the pieces fit), `docs/DECISIONS.md` (what was settled and what is open) and
`docs/RUNBOOK.md` (exact commands for the workstation).
