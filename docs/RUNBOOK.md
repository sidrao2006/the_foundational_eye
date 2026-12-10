# Runbook (GPU workstation)

## Once

```
git clone --recurse-submodules https://github.com/sidrao2006/the_foundational_eye.git && cd the_foundational_eye
scripts/setup.sh
```

`setup.sh` makes `.venv`, installs torch 2.14.1 (CUDA 13.0 build) and `requirements.txt`, and fetches the Notre Dame submodule. It can be run again,
writes only inside the repository, and needs no sudo.

Then, once:

* Datasets: put them in `datasets/` in the repository (or a link to them), or give their folder in `machine.yaml`. Runs go to `runs/`, also changeable there
  (`cp machine.example.yaml machine.yaml`; it shows the keys).

The segmenter weights download from Google Drive on first use, and every backbone from its Hugging Face repository, each checked against a pinned SHA-256.
Nothing is downloaded by hand. The Hugging Face cache is `~/.cache/huggingface` (set `HF_HOME` for another place).

## Running the study

One command per package, in this order. Each logs to the console and to `runs/<run_name>/logs/run.log`, and resumes where it stopped when run again.
Nothing in the YAML files needs editing.

| Command | Does | Look at |
|---|---|---|
| `python dataprep/run.py` | dataset inventory, manifest, characterisation | `explore/report.md`; duplicates and decode counts (`docs/DECISIONS.md` 1 and 2) |
| `python preprocess/run.py` | segmentation and 224 px crops | the failure counts in the log |
| `python checks/run.py` | unit tests, manifest, QC contact sheets, model hooks, memory, a short real run | `checks/report.txt`: every line `ok`; the sheets in `qc/` |
| `python probing/run.py` | splits (stops if one breaks its rules), then every model | the log: model, block, readout, task, split and seed of the step running |
| `python analysis/run.py` | metrics, hypothesis tests, tables, figures | `tables/`, `figures/` |

End of study: `IRIS_STEPS=preprocess:ablation_crops python preprocess/run.py`, then `IRIS_STEPS=probing:crop_ablation,metadata_probe python probing/run.py`,
then `python analysis/run.py` again. `IRIS_STEPS=<package>:<step>,<step>` runs the listed steps of that package instead of its default list.
