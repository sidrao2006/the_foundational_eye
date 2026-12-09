#!/usr/bin/env bash
# Run one stage of the study; each stage ends with the check that must pass before the next. A stopped run resumes when run again.
# Usage: scripts/stage.sh <stage>
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate

step() { IRIS_STEPS="$1:$2" python "$1/run.py"; }   # step <package> <step,step>

case "${1:-}" in
    unit)      step checks unit ;;
    explore)   step dataprep explore ;;
    manifest)  step dataprep manifest,characterise && step checks manifest ;;
    crops)     step preprocess crops && step checks qc ;;
    splits)    step probing splits && step checks splits ;;
    hooks)     step checks hooks ;;
    resources) step checks resources ;;
    smoke)     step checks smoke ;;
    models)    step probing models ;;
    analysis)  python analysis/run.py ;;
    end)       step preprocess ablation_crops && step probing crop_ablation,metadata_probe && python analysis/run.py ;;
    *)         echo "usage: scripts/stage.sh unit|explore|manifest|crops|splits|hooks|resources|smoke|models|analysis|end" >&2; exit 1 ;;
esac
