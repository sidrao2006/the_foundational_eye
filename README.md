# Iris PAD layer-wise probing study

Code for the study described in the *Study Overview* and *Implementation Plan* (claude.ai doc).
Four runnable packages (`dataprep`, `preprocess`, `probing`, `analysis`), a shared library (`common`)
and a separate `checks` package. Each package is configured only by its own `config.yaml` and run with
`python <package>/run.py` (no arguments). Packages talk only through files under `runs_root/run_name`.

## Setup (once per computer)

GPU workstation (Linux, CUDA 13.0): `scripts/setup.sh`, then `docs/RUNBOOK.md`. `requirements.txt` pins every package and was tested on
Python 3.14; torch 2.14.1 is the newest with a CUDA 13.0 build for Python 3.14 (2.15 ships CUDA 13.2 only).

Any other computer:

```
python3.14 -m venv .venv && source .venv/bin/activate
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu   # or the index of your CUDA version
pip install -r requirements.txt
pip install -e .                       # makes common, checks, ... importable from every run.py
git submodule update --init third_party/OpenSourceIrisRecognition
cp machine.example.yaml machine.yaml   # then edit: what differs on this computer (runs_root, datasets_root)
```

## Check the setup

```
python checks/run.py      # writes runs/<run_name>/checks/report.txt; the steps in checks/config.yaml, `unit` alone is enough on a laptop
```

## Run the study

`python dataprep/run.py`, `python preprocess/run.py`, `python probing/run.py`, `python analysis/run.py` (details in `docs/RUNBOOK.md`).
Each package logs to the console and to `runs/<run_name>/logs/run.log`.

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

The design and architecture are in the claude.ai Doc (Study Overview, Study Design Discussion, Implementation Plan).
`docs/DECISIONS.md` lists what is pending and the implementation choices the plan does not cover; `docs/RUNBOOK.md` has the commands for the workstation.

## Working rules

* The datasets never leave the owner's computer. An assistant may run scripts on it and look at counts, header fields, hashes and statistics only, never at images;
  the QC contact sheets (`checks qc`) are for the owner to look at.
* Code is clean, concise and self-explanatory with few comments; each package is configured only by its own YAML and run with `python <package>/run.py`.
* Commits are signed off (`git commit -s`) as Aneesh Rao <sidrao2006@gmail.com> with no assistant co-author line; the owner runs `git push`.
