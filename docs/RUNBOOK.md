# Runbook (GPU workstation)

## Once

```
git clone --recurse-submodules https://github.com/sidrao2006/the_foundational_eye.git && cd the_foundational_eye
scripts/setup.sh
```

`setup.sh` makes `.venv`, installs torch 2.14.1 (CUDA 13.0 build) and `requirements.txt`, fetches the Notre Dame submodule and clones the DINOv3 code into
`/opt/dinov3`. It can be run again. It prints the DINOv3 code commit; it needs `/models` and `/opt/dinov3` to be writable by you.

By hand, once:

* DINOv3 B/16: download it with your own Meta link to `/models/dinov3_vitb16.pth`, then put its SHA-256 (`sha256sum`) in `probing/config.yaml`.
* Datasets under `/data/iris` and runs under `/data/iris_probe/runs` (the tracked defaults). Anywhere else: `cp machine.example.yaml machine.yaml` and edit it.

The segmenter weights, MAE B/16 and DINOv3 L/16 download themselves on first use and are checked against their pinned SHA-256.
The other models come from their hubs (DINOv2, OpenCLIP, timm).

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

Copy the results back with `rsync -av workstation:/data/iris_probe/runs/<run_name>/ runs/<run_name>/` where needed.
