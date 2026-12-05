#!/usr/bin/env bash
# Create the Python environment for the experiments.
#   bash environment/setup.sh            # uses conda if available, else python3.11 -m venv
#   ENV_DIR=/some/path bash environment/setup.sh
# Python 3.11 is required (numpy 1.26.4, which the paper's numbers were produced with, has no 3.13 wheels).
set -euo pipefail
cd "$(dirname "$0")/.."
ENV_DIR=${ENV_DIR:-"$PWD/.venv"}

if command -v conda >/dev/null 2>&1; then
  echo "creating conda environment at $ENV_DIR (Python 3.11)"
  conda create -y -q -p "$ENV_DIR" python=3.11
  PY="$ENV_DIR/bin/python"
elif command -v python3.11 >/dev/null 2>&1; then
  echo "creating venv at $ENV_DIR with python3.11"
  python3.11 -m venv "$ENV_DIR"
  PY="$ENV_DIR/bin/python"
else
  echo "Need conda or python3.11. Install Miniconda (https://docs.conda.io) or python3.11, then re-run." >&2
  exit 1
fi

"$PY" -m pip install -q --upgrade pip
# On Linux without a GPU, the CPU build of torch is much smaller:
if [[ "$(uname)" == "Linux" ]] && ! command -v nvidia-smi >/dev/null 2>&1; then
  "$PY" -m pip install -q --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
fi
"$PY" -m pip install -q -r environment/requirements.txt

"$PY" - <<'CHECK'
import numpy, scipy, sklearn, xgboost, pandas, torch, transformers, sentence_transformers
print("environment ready:", "numpy", numpy.__version__, "| torch", torch.__version__,
      "| transformers", transformers.__version__, "| xgboost", xgboost.__version__,
      "| CUDA available:", torch.cuda.is_available())
CHECK
echo
echo "Activate with:  source \"$ENV_DIR/bin/activate\"   (or: conda activate \"$ENV_DIR\")"
echo "Then run:       bash run_all.sh"
