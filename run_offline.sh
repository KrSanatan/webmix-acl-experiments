#!/usr/bin/env bash
# Run the remaining experiments on THIS machine without internet, in order of importance.
# Needs: the project environment (.venv, from environment/setup.sh) and the models already downloaded
# (GPT-2, GPT-2-medium, MiniLM, RADAR in ~/.cache/huggingface; Ollama models llama3.2:3b and qwen2.5:3b).
#
#   bash run_offline.sh            # starts in the background; safe to close the terminal
#   tail -f results/offline_run_log.txt   # watch progress
#
# Every step is resumable: if the Mac restarts, run the same command again and finished work is skipped.
set -euo pipefail
cd "$(dirname "$0")"
PY="$PWD/.venv/bin/python"
[[ -x "$PY" ]] || { echo "No .venv found. Run environment/setup.sh first (needs internet once)." >&2; exit 1; }
LOG="results/offline_run_log.txt"
mkdir -p results work

if [[ "${1:-}" != "--foreground" ]]; then
  # keep the Mac awake (-i: no idle sleep) and survive closing the terminal
  nohup caffeinate -i bash "$0" --foreground >> "$LOG" 2>&1 &
  echo "Started in the background (pid $!). Progress: tail -f $LOG"
  exit 0
fi

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
step() { printf '\n=== %s   (%s)\n' "$1" "$(date '+%Y-%m-%d %H:%M')"; }

step "start: offline mode on; $("$PY" -c 'import torch,transformers,numpy;print("torch",torch.__version__,"transformers",transformers.__version__,"numpy",numpy.__version__)')"

step "1/3  Exp 2 (minimal): original prompt with truncated vs FULL input, 2 local models  (~3-5 h)"
if curl -s -m 3 http://localhost:11434/api/tags >/dev/null; then
  "$PY" acl/exp2_prompt_sweep.py --models llama3.2:3b qwen2.5:3b --conditions P0-replica P0-full --per-bin 30 --short 30
else
  echo "Ollama is not running: skipped. Start the Ollama app (or 'ollama serve') and run this script again."
fi

step "2/3  Exp 4: RADAR + GPT-2 statistics on the FULL in-domain set  (~2-3 h)"
"$PY" acl/exp4_more_detectors.py --device cpu

step "3/3  Exp 1: formatting vs length, full counterfactual re-scoring  (~15-18 h)"
"$PY" acl/exp1_formatting_vs_length.py --rescore --device cpu

step "done. New results are in results/"
