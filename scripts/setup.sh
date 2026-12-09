#!/usr/bin/env bash
# One-time setup of the GPU workstation (Linux, Python 3.14, CUDA 13.0). Safe to run again.
set -euo pipefail
cd "$(dirname "$0")/.."

[ -d .venv ] || python3.14 -m venv .venv
source .venv/bin/activate
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
pip install -e .
git submodule update --init third_party/OpenSourceIrisRecognition

for directory in /models /opt/dinov3; do
    mkdir -p "$directory" 2>/dev/null || { echo "cannot create $directory: run 'sudo mkdir -p $directory && sudo chown $USER $directory', then rerun" >&2; exit 1; }
done
[ -e /opt/dinov3/.git ] || git clone https://github.com/facebookresearch/dinov3 /opt/dinov3
echo "DINOv3 code is at commit $(git -C /opt/dinov3 rev-parse HEAD)"

echo "Done. By hand: put the DINOv3 B/16 file at /models/dinov3_vitb16.pth (your own Meta link) and its SHA-256 in probing/config.yaml."
echo "Datasets are expected under /data/iris and runs under /data/iris_probe/runs; other places go in machine.yaml (see machine.example.yaml)."
