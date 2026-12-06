#!/usr/bin/env bash
# Run every experiment in order. Each step is resumable: re-running skips work that is already done.
#
#   bash run_all.sh                 # everything; CPU is fine, a GPU is much faster for steps 5-6
#   DEVICE=cuda bash run_all.sh     # use an NVIDIA GPU (or DEVICE=mps on Apple Silicon)
#   QUICK=1 bash run_all.sh         # small smoke test of every step (~30-60 min on CPU)
#   SKIP_LLM=1 bash run_all.sh      # skip step 7 (needs Ollama or an API)
#
# Results land in results/; intermediate files in work/. Copy results/ back when done.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
DEVICE=${DEVICE:-cpu}
QUICK=${QUICK:-0}
LOG=results/run_log.txt
mkdir -p results work
step() { printf '\n=== %s   (%s)\n' "$1" "$(date '+%Y-%m-%d %H:%M')" | tee -a "$LOG"; }

"$PY" - <<'CHECK' | tee -a "$LOG"
import platform, numpy, torch, transformers, xgboost
print("python", platform.python_version(), "| numpy", numpy.__version__, "| torch", torch.__version__,
      "| transformers", transformers.__version__, "| xgboost", xgboost.__version__, "| cuda", torch.cuda.is_available())
CHECK

if [[ "$QUICK" == "1" ]]; then LIMIT_EXP1="--limit 200"; LIMIT_EXP4="--indomain-limit 300"; EXP2="--per-bin 2 --short 2"
else LIMIT_EXP1=""; LIMIT_EXP4=""; EXP2="--per-bin 30 --short 30"; fi

step "1/7  Exp 0  pipeline audit: input truncation, source identity, fold check   (~1 min)"
"$PY" acl/exp0_pipeline_audit.py 2>&1 | tee -a "$LOG"

step "2/7  Exp 3  length-attributable AUROC, exact pair decomposition              (~1 min)"
"$PY" acl/exp3_length_attribution.py 2>&1 | tee -a "$LOG"

step "3/7  Theory: transport prediction of the reversed split; length attractor     (~2 min)"
"$PY" acl/theory_transport.py 2>&1 | tee -a "$LOG"
"$PY" acl/theory_attractor.py 2>&1 | tee -a "$LOG"

step "4/7  Exp 5  prevalence-estimation bias on the contamination splits            (~1 min)"
"$PY" acl/exp5_prevalence_bias.py 2>&1 | tee -a "$LOG"

step "5/7  Exp 4  RADAR + GPT-2 statistics through CAP        (CPU ~2-3 h, GPU minutes)"
"$PY" acl/exp4_more_detectors.py --device "$DEVICE" $LIMIT_EXP4 2>&1 | tee -a "$LOG"

step "6/7  Exp 1  formatting vs length, counterfactual re-scoring  (CPU ~15-18 h, GPU 1-2 h)"
"$PY" acl/exp1_formatting_vs_length.py --rescore --device "$DEVICE" $LIMIT_EXP1 2>&1 | tee -a "$LOG"

if [[ "${SKIP_LLM:-0}" != "1" ]]; then
  step "7/7  Exp 2  prompt sweep with local models via Ollama   (hours; see README)"
  if curl -s -m 3 "${OLLAMA_HOST:-http://localhost:11434}/api/tags" >/dev/null; then
    "$PY" acl/exp2_prompt_sweep.py $EXP2 2>&1 | tee -a "$LOG"
  else
    echo "Ollama is not running: skipping Exp 2. Start it with 'ollama serve' and pull the models (README)." | tee -a "$LOG"
  fi
fi

step "done. Results are in results/  - copy that folder back."
