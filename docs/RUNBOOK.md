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

## Each stage

`scripts/stage.sh <stage>` runs one stage with its check; nothing in the YAML files needs editing. Run them in order and read the output before the next one.

| Stage | Does | Look at |
|---|---|---|
| `unit` | all unit tests | all pass |
| `explore` | dataset inventory | counts, header fields |
| `manifest` | manifest and characterisation, then its check | decode counts per dataset, duplicates (`docs/DECISIONS.md` 1 and 2) |
| `crops` | segmentation and 224 px crops, then the QC contact sheets | failure rate by dataset and PAI; the sheets |
| `splits` | P1/P2/P3 splits, then their check | check passes |
| `hooks` | every model's block hooks against its reference forward pass | all models pass |
| `resources` | memory and time per model | fits the GPU |
| `smoke` | a short real run | passes |
| `models` | the main probing runs (resume after a stop by running it again) | `runs/<run_name>/probing/` |
| `analysis` | tables, figures, hypothesis tests | `runs/<run_name>/analysis/` |
| `end` | crop ablation, metadata probe, analysis again | |

