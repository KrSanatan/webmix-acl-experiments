#!/usr/bin/env bash
# Build the feature-extraction environment used to recompute SynDet-Lite's out-of-domain AUROC.
#
# Separate from the pinned reproduction environment on purpose. The pinned interpreter
# (/usr/bin/python3.10) carries the numpy/scipy/sklearn/xgboost versions the release pins but no
# torch, transformers, spacy or sentence-transformers, and those four are what feature extraction
# needs. Installing them into the pinned interpreter would change the environment the release
# claims to reproduce under, so they go into a venv beside it instead.
#
# Torch comes from the CPU index. The feature extraction is a forward pass over 1,478 short
# documents; a CUDA build would add several gigabytes of download for no benefit on this host.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV="$ROOT/experiments/featenv"

/usr/bin/python3.10 -m venv "$VENV"
# shellcheck disable=SC1091
. "$VENV/bin/activate"

python -m pip install --upgrade pip wheel
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.4.1'
python -m pip install \
    'numpy==1.26.4' \
    'scipy==1.14.1' \
    'scikit-learn==1.5.2' \
    'xgboost==2.1.4' \
    'transformers==4.44.2' \
    'spacy==3.7.5' \
    'sentence-transformers==3.0.1'
# spacy 3.7.5 pulls typer, which imports click but does not pin it away from the 8.2 line that
# dropped NoSuchOption; without this the model download fails on import.
python -m pip install 'click<8.2'
python -m spacy download en_core_web_sm

python - <<'PY'
import numpy, scipy, sklearn, xgboost, torch, transformers, spacy, sentence_transformers
spacy.load("en_core_web_sm")
print("READY")
for module in (numpy, scipy, sklearn, xgboost, torch, transformers, spacy, sentence_transformers):
    print(f"  {module.__name__:22s} {module.__version__}")
PY
