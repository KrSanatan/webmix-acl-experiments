#!/usr/bin/env bash
# Re-run the detectors behind experiments/results/raw/, with the configuration each recorded run used.
#
#   bash experiments/scripts/run_detectors.sh                      # every run, in the order below
#   ONLY=fast_detectgpt_gpt2_cpu bash experiments/scripts/run_detectors.sh
#   DEVICE=cuda:0 bash experiments/scripts/run_detectors.sh        # where the non-CPU runs go
#
# Runs with _cpu in the name were recorded on the CPU in float32. A repeat of fast_detectgpt_gpt2_cpu on
# a second machine gave the same AUROC to every digit and per-document scores within 2e-5. The
# others were recorded on an accelerator: Binoculars and the judge in float16, DetectGPT in float32.
# The Falcon-7B pair and the 32B judge need a large accelerator; the GPT-2 runs do not. DetectGPT was
# recorded in shards (see combine_shards.py); every document's perturbations are seeded from its id,
# so an unsharded run scores each document exactly as the sharded one did. Outputs go to
# experiments/results/rerun/ so the recorded files are never overwritten.
set -euo pipefail
cd "$(dirname "$0")/../.."

PY=${PYTHON:-python3}
BENCH=data/ood_v2/ood_large_benchmark.jsonl
OUT=experiments/results/rerun
DEVICE=${DEVICE:-auto}
mkdir -p "$OUT"

run() {
  local name=$1; shift
  if [[ -n "${ONLY:-}" && "$ONLY" != "$name" ]]; then return 0; fi
  printf '\n=== %s\n' "$name"
  "$PY" "$@" --out "$OUT/$name"
}

run binoculars_gpt2_pair_cpu experiments/scripts/binoculars_per_document.py \
    --observer gpt2 --performer gpt2-medium --bench "$BENCH" --device cpu
run binoculars_gpt2_large_xl_accel experiments/scripts/binoculars_per_document.py \
    --observer gpt2-large --performer gpt2-xl --bench "$BENCH" --device "$DEVICE"
run binoculars_falcon7b_accel experiments/scripts/binoculars_per_document.py \
    --observer tiiuae/falcon-7b --performer tiiuae/falcon-7b-instruct --bench "$BENCH" --device "$DEVICE"
run fast_detectgpt_gpt2_cpu experiments/scripts/fast_detectgpt_per_document.py \
    --scoring-model gpt2 --bench "$BENCH" --device cpu --dtype float32 --max-len 512
run fast_detectgpt_falcon7b_cpu experiments/scripts/fast_detectgpt_per_document.py \
    --scoring-model tiiuae/falcon-7b-instruct --sampling-model tiiuae/falcon-7b --bench "$BENCH" \
    --device cpu --dtype float32 --max-len 512
run detectgpt_b25 experiments/scripts/detectgpt_per_document.py \
    --scorer gpt2 --perturber t5-small --n-perturb 25 --subset 500 --selection balanced --seed 42 \
    --bench "$BENCH" --device "$DEVICE" --dtype float32
run detectgpt_b100 experiments/scripts/detectgpt_per_document.py \
    --scorer gpt2 --perturber t5-small --n-perturb 100 --subset 500 --selection balanced --seed 42 \
    --bench "$BENCH" --device "$DEVICE" --dtype float32
run llm_judge_qwen32b_accel experiments/scripts/llm_judge_per_document.py \
    --model Qwen/Qwen2.5-32B-Instruct --bench "$BENCH" --subset 500 --selection balanced --seed 42 \
    --device "$DEVICE" --dtype float16

# The reversed-length split (CAP Step 5 for the zero-shot detectors, inversion_zero_shot.py).
INV=derived/original_generation/original_gen_combined.jsonl
[[ -f "$INV" ]] || "$PY" tools/combine_original_generation.py
run fast_detectgpt_gpt2_cpu_inversion experiments/scripts/fast_detectgpt_per_document.py \
    --scoring-model gpt2 --bench "$INV" --device cpu --dtype float32 --max-len 512
run binoculars_gpt2_pair_cpu_inversion experiments/scripts/binoculars_per_document.py \
    --observer gpt2 --performer gpt2-medium --bench "$INV" --device cpu
