#!/usr/bin/env bash
# Regenerate every locally reproducible number in the paper, in dependency order.
#
#   bash reproduce.sh              # CPU only, no downloads
#   bash reproduce.sh --with-lm    # also the steps that load language-model weights
#
# Wall-clock estimates are for eight idle cores. They are not promises: the
# gradient-boosted steps scale with core count, and running two of them at once
# on the same machine makes both several times slower.
#
# What this script does not regenerate, and why, is listed at the end.

set -euo pipefail
cd "$(dirname "$0")"

WITH_LM=0
[[ "${1:-}" == "--with-lm" ]] && WITH_LM=1

PY=${PYTHON:-python3}
step() { printf '\n=== %s\n' "$1"; }

$PY - <<'CHECK'
import sys
if sys.version_info[:2] < (3, 10):
    raise SystemExit("Python 3.10 or newer required")
import numpy, sklearn, xgboost  # noqa: F401
CHECK

step "1/14  audit every released file, separate the R1 text variants  (~2 min)"
$PY -m webmix audit

# 114 released rows carry cp1252 mojibake in the C1 control range, which the strict reader in
# webmix/io.py rejects, so the next two steps cannot read the released files directly. The repair
# reverses the mis-decode into copies under derived/ and never touches data/, so the digests in
# data/croissant.json keep verifying. It leaves the fold assignment unchanged and checks that it
# does; see the header of the tool for the rule and the checks.
step "2/14  repair the cp1252 mojibake into derived copies  (~1 min)"
$PY tools/repair_mojibake_text.py
REPAIRED=derived/text_repair
CLEAN_INPUTS=(--train "$REPAIRED/benchmark/webmix_collapse_v5_train.jsonl"
              --master "$REPAIRED/benchmark/webmix_collapse_v5_master.jsonl"
              --seed-corpus "$REPAIRED/seed/seed_corpus.jsonl")

step "3/14  fixed 5-fold component manifest over the cached intersection  (~1 min)"
$PY -m webmix folds --cached-intersection "${CLEAN_INPUTS[@]}"

step "4/14  grouped cross-validation on the historical feature cache  (~10 min)"
$PY -m webmix evaluate-cached "${CLEAN_INPUTS[@]}"

step "5/14  corpus statistics by generation depth  (~1 min)"
$PY audit/scripts/corpus_depth_stats.py

step "6/14  per-domain OOD AUROC with seeded bootstrap intervals  (~3 min)"
$PY audit/scripts/ood_bootstrap_ci.py

if $PY -c "import matplotlib" >/dev/null 2>&1; then
  step "7/14  redraw the original CAP figure (superseded, see step 9)  (~5 s)"
  $PY audit/scripts/make_length_confound_figure.py

  step "8/14  redraw the original per-domain OOD figure (superseded)  (~5 s)"
  $PY audit/scripts/make_ood_domain_figure.py
else
  printf '\nSteps 7 and 8 skipped: matplotlib is not installed.\n'
  printf 'pip install -r audit/requirements.txt to draw the two figures.\n'
fi

# The next two are imported runners that hardcode the original tree's layout, so they go through
# the wrapper that supplies it. They also need pandas: pip install -r audit/requirements.txt
# Step 9's runner iterates an unordered set of identifiers, so its row order, and with it the fold
# composition, depends on Python's string hashing. The wrapper pins PYTHONHASHSEED so the run repeats;
# without that its pooled AUROC moves between 0.9884 and 0.9887 and its smallest strata move by 0.018.
step "9/14  redraw the figures AS THEY APPEAR IN THE PAPER  (~10 s)"
# Steps 7 and 8 redraw the original figures, which read the in-domain ensemble on
# the id-grouped basis. The paper quotes one basis throughout, the component-grouped
# 0.987, and its two figures come from the script below, which prints every value it
# draws so the figures can be checked without opening the images.
$PY experiments/scripts/make_paper_figures.py

# Every cross-detector and recomputation result in the paper comes from the scripts below. They read
# the shipped per-document scores and cached feature matrices, so nothing is downloaded and nothing
# runs on an accelerator. They overwrite experiments/results/, so a copy of the shipped files is kept
# first and the regenerated files are compared with it; only recorded paths and platform strings
# should differ.
step "10/14 CAP and every analysis that reads the per-document scores  (~6 min)"
[[ -d experiments/results_shipped ]] || cp -r experiments/results experiments/results_shipped
for script in cap_cross_detector cap_step4_cross bootstrap_cap_table ood_common_rows \
              operating_points protocol_robustness recompute_syndet_ood recompute_original_gen \
              depth_evaluation inversion_zero_shot generator_length_check; do
  $PY "experiments/scripts/$script.py" > "experiments/results/$script.log" 2>&1
done
$PY experiments/scripts/length_distribution.py --data data \
    --out experiments/results/length_distribution.json > experiments/results/length_distribution.log 2>&1
$PY tools/compare_json_results.py experiments/results_shipped experiments/results

step "11/14 pooled out-of-fold predictions, stratified by contamination and model  (~10 min)"
$PY audit/run_imported_runner.py audit/scripts/stratified_oof.py

step "12/14 contamination robustness at a fixed operating point  (~15 min)"
$PY audit/run_imported_runner.py audit/scripts/contamination_robustness.py

step "13/14 signal ablation under both fold rules  (~90 min, 11 configurations each)"
$PY audit/scripts/ablation_grouped.py \
    --out audit/results/ablation/ablation_both_protocols.json

step "14/14 exact-duplicate text leakage, three grouping protocols  (~40 min)"
$PY audit/scripts/duplicate_text_leakage.py

if [[ $WITH_LM -eq 1 ]]; then
  step "LM 1/3  Binoculars at GPT-2 scale, full OOD set  (~60 min, downloads ~1.9 GB)"
  $PY audit/scripts/binoculars_scale_ladder.py --observer gpt2 --performer gpt2-medium \
      --subset 0 --out audit/results/binoculars/rerun_gpt2_pair_full1478.json

  step "LM 2/3  independent Binoculars re-implementation, 500-document subset  (~20 min)"
  $PY audit/scripts/binoculars_independent_verifier.py \
      --out audit/results/binoculars/rerun_verifier_subset500.json

  step "LM 3/3  DetectGPT at the shipped 25-perturbation budget  (~90 min)"
  $PY audit/scripts/detectgpt_configurable_scorer.py --scorer gpt2 --n-perturb 25 \
      --subset 500 --out results/detectgpt/detectgpt_25.json
else
  printf '\nSkipping the language-model steps. Re-run with --with-lm to include them.\n'
fi

cat <<'NOTES'

Not regenerated by this script:

  Language-model detector    Binoculars at GPT-2-large and Falcon-7B scale, DetectGPT at 25 and
  runs                       100 perturbations and the Qwen2.5-32B judge ran on an accelerator, and
                             Fast-DetectGPT at Falcon scale takes about 90 CPU minutes. Their
                             per-document scores ship in experiments/results/raw/ and step 10
                             recomputes every AUROC and CAP cell from them. The runners are in
                             experiments/scripts/; see experiments/README.md.
  Feature re-extraction      Step 10 reads the cached ported feature matrices. Re-extracting them
                             needs torch, transformers, spaCy and sentence-transformers, which
                             experiments/scripts/build_featenv.sh installs, and --refresh.
  RoBERTa and DeBERTa        Fine-tuning runs. Their metrics are shipped under historical/results/
                             and their settings are in Appendices H and I of the paper.
  The historical ablation    Step 13 recomputes every cell under both fold rules. It does not
  file                       reproduce historical/results/ablation_results.json, whose full-model
                             0.981 is 0.007 below both recomputations; the likeliest cause is an
                             earlier version of the feature caches, which was not recorded.
  The shipped stratified     Step 11 reproduces the shipped file only to within the run-to-run spread
  breakdown                  of the script it came from, which is 0.9884 to 0.9887 overall and up to
                             0.018 in the smallest strata. The shipped values sit inside that spread.

Outputs land under results/, derived/, audit/results/ and experiments/results/. Nothing
writes to data/.
Steps 2 to 4 were run this way before release and their output is shipped under
results/verified_indomain/ with a README, so a fresh run can be diffed against it rather than
compared to a claim.
NOTES
