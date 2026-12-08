# Runbook for the GPU workstation

Nothing here is run by the assistant: it cannot reach the workstation. Run each block in order and stop at the first
failure; each stage ends with a check that must pass before the next stage.

## 0. Get the code onto the workstation

From the laptop (replace `ws` with your ssh host; `runs/` and `machine.yaml` are not copied):

```
rsync -av --exclude runs --exclude machine.yaml --exclude .venv --exclude __pycache__ --exclude '*.egg-info' \
      /Users/sidrao2006/dev/iris_probe/code/ ws:~/iris_probe/code/
```

(or `git push` from the laptop and `git pull` on the workstation, once a remote exists.)

## 1. Environment (once)

```
ssh ws
cd ~/iris_probe/code
python3.11 -m venv .venv && source .venv/bin/activate
nvidia-smi                                   # note the CUDA version; choose cu126, cu128, ... below
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
pip install -e .
cp machine.example.yaml machine.yaml         # then edit it (section 2)
```

## 2. `machine.yaml` on the workstation

```
runs_root: /data/iris_probe/runs
dataprep:   {datasets_root: /data/iris}
preprocess: {segmenter: {cuda: true}}
probing:
  models:
    mae_b16:    {weights: /models/mae_pretrain_vit_base.pth}
    dinov3_b16: {weights: /models/dinov3_vitb16.pth}      # you must supply this file
    dinov3_l16: {weights: /models/dinov3_vitl16.pth}
```

Only keys that differ from the tracked `config.yaml` belong here; nested sections are merged key by key, so the
`weights:` line above changes only that key of the model entry.

## 3. Weights and third-party code

```
mkdir -p /models && cd /models
wget https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_base.pth
git clone https://github.com/facebookresearch/dinov3 /opt/dinov3        # then record the commit: git -C /opt/dinov3 rev-parse HEAD
pip install gdown
# DINOv3 L/16: the backbone file is in the Notre Dame iris-fm-tools Drive folder (Meta's licence is yours to judge); its SHA-256 starts 8aa4cbdd
gdown --folder https://drive.google.com/drive/folders/1XwFMKeNyBMkHOcbJ-8P6iwcDNxZQ9MzD -O /models/dinov3_drive   # then copy the L/16 file to /models/dinov3_vitl16.pth
cd ~/iris_probe/code
git submodule update --init third_party/OpenSourceIrisRecognition        # at commit 90a72ff
# segmenter weights: Google Drive folder 1GU3jccid9ljghZrV5CvcLY4xuhWSaEsM (mask net), and the 1543 circle net from folder 1TrDiqw5-JyIIP9pEwB742yNwjg-IeN3j
# place them in third_party/OpenSourceIrisRecognition/methods/HDBIF/Python/models/ and the BSIF filter in .../filters_pt/finetuned_bsif_eyetracker_data/
```

### DINOv3 B/16 (you have the access link)

Meta's weight links are personal and expire, so do not paste them into the repo or into chat. Download on the workstation:

```
wget -O /models/dinov3_vitb16.pth '<your link>'
sha256sum /models/dinov3_vitb16.pth          # send me this hash (or put it in probing/config.yaml as dinov3_b16 sha256:)
```

The pin makes every later run verify the file. Nothing else about the model needs to be shared.

## 4. Stages (edit `steps:` in the package's config.yaml, then run)

| # | Stage | Command | Must pass before going on |
|---|---|---|---|
| 1 | unit tests | `python checks/run.py` (`steps: [unit]`) | all green |
| 2 | dataprep explore | `python dataprep/run.py` (`steps: [explore]`) | read `explore/report.md`, fix dataset rules |
| 3 | manifest | `python dataprep/run.py` (`steps: [manifest, characterise]`), then `checks` `steps: [manifest]` | check passes; confound table reviewed |
| 4 | crops | `python preprocess/run.py` (`steps: [crops]`) | then `checks` `steps: [qc]` and look at `runs/<run>/qc/*.png` |
| 5 | splits | `python probing/run.py` (`steps: [splits]`), then `checks` `steps: [splits]` | check passes |
| 6 | hooks | `checks` `steps: [hooks]` (models listed in `checks/config.yaml`) | all differences 0.0 or within tolerance; pins accepted |
| 7 | resources | `checks` `steps: [resources]` | projections fit disk and GPU |
| 8 | smoke | `checks` `steps: [smoke]` | stopped-and-resumed equals uninterrupted |
| 9 | main run | `python probing/run.py` (`steps: [models]`), a model at a time if you like (edit `models:`) | all models done |
| 10 | analysis | `python analysis/run.py` | tables and figures written; `hypothesis_summary` read |
| 11 | end of study | `preprocess` `[ablation_crops]`, `probing` `[crop_ablation, metadata_probe]` (and `post_attention` if chosen), then `analysis` again | – |

A stopped main run is resumed by running the same command again. Long runs: `nohup python probing/run.py > run.log 2>&1 &`
or `tmux`; the log is also in `runs/<run>/logs/`.

## 5. Bringing results back to the laptop

```
rsync -av ws:/data/iris_probe/runs/study_v1/{analysis,tables,figures,checks,logs} ./runs/study_v1/
```

Scores and features stay on the workstation; the analysis outputs contain no images.
