#!/usr/bin/env bash
# One-time setup of the GPU workstation (Linux, Python 3.14, CUDA 13.0). Safe to run again. Writes only inside the repository.
set -euo pipefail
cd "$(dirname "$0")/.."

[ -d .venv ] || python3.14 -m venv .venv
source .venv/bin/activate
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
pip install -e .
git submodule update --init third_party/OpenSourceIrisRecognition

echo "Done. Model weights download from Hugging Face on first use; nothing else is needed by hand."
echo "Datasets and runs default to datasets/ and runs/ in this folder; other places go in machine.yaml (see machine.example.yaml)."
