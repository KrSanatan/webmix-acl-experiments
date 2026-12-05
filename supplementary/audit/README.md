# Audit scripts for the benchmark-level numbers

This directory holds the scripts that audit the benchmark-level numbers in the paper, together with
their results and run logs. It is kept apart from `historical/`, which holds the result files and
source copies of the original experiments: every file here has a script next to it, a log where one
was retained, and a recorded status saying how far the value can be trusted.

`historical/provenance.json` defines the status vocabulary once and records the source digest of
every imported file. Nothing here is part of the audited `webmix` package, so these scripts do not
share its validation guarantees.

The detector comparisons and every recomputation of the feature ensemble live in `experiments/`
instead, because they needed one score per document. Where a result below has a successor there,
this file says so.

## What each script checks

| Question | Script | Result |
|---|---|---|
| Binoculars with the score oriented as published, at three observer/performer scales | `binoculars_scale_ladder.py`, with an independent re-implementation in `binoculars_independent_verifier.py` | `results/binoculars/` |
| Threshold-sensitive metrics per contamination level, since AUROC ignores base rate | `contamination_robustness.py` | `results/contamination/` |
| Whether DeepSeek-R1's `<think>` traces explain its low AUROC | `r1_corrected_scale.py`, `r1_bootstrap_ci.py`, and the stripping routine in `webmix/text.py` | `results/r1/` |
| Detection stratified by contamination level and by source model | `stratified_oof.py` | `results/stratified/` |
| DetectGPT at its prescribed 100 perturbations | `detectgpt_perturbation_budget.py`, `detectgpt_configurable_scorer.py` | no completed run here; see below |
| Whether the ablation file reproduces from the released caches | `ablation_grouped.py` | `results/ablation/` |
| What the 679 duplicate human documents are worth | `duplicate_text_leakage.py` | `results/ablation/duplicate_text_leakage.json` |
| Why CAP Step 2 gives 0.964 or 0.898 depending on the protocol | `residualization_protocol.py` | `results/confound/residualization_protocol.json` |
| Per-domain intervals for RoBERTa and the release's shipped ensemble predictions | `ood_bootstrap_ci.py` | `results/ood/bootstrap_ci.json` |
| Corpus statistics by generation depth | `corpus_depth_stats.py` | `results/corpus/depth_stats.json` |

Two figure scripts, `make_length_confound_figure.py` and `make_ood_domain_figure.py`, draw figures
from the release's shipped out-of-domain predictions and are kept for comparison. The paper's figures
come from `experiments/scripts/make_paper_figures.py`, which reads the recomputations.

## Binoculars

The metric of Hans et al. (2024) is a ratio of perplexity to cross-perplexity. Machine text scores
low on it, so AUROC has to be computed against the negated score. A first implementation with an
error in its cross-perplexity computation gave 0.378 on these documents at GPT-2 scale; implemented as
published, the same pair gives 0.722. The ladder separates that fix from the model scale:

| Observer / performer | Documents | AUROC | Status |
|---|---|---|---|
| gpt2 / gpt2-medium | 1,478 | 0.7219 | `local_cpu_deterministic` |
| gpt2-large / gpt2-xl | 1,478 | 0.7872 | `schema_variant_single_run` |
| falcon-7b / falcon-7b-instruct | 1,478 | 0.8486 | `accelerator_single_run_not_retained` |
| gpt2 / gpt2-medium | 500 | 0.7743 | `local_cpu_reproduced` |
| gpt2-large / gpt2-xl | 500 | 0.8268 | `local_cpu_deterministic` |
| falcon-7b / falcon-7b-instruct | 500 | 0.8516 | `accelerator_single_run_not_retained` |

All three full-set rungs were later re-run with one score per document by
`experiments/scripts/binoculars_per_document.py`, which uses this script's scoring function
unchanged: 0.7219487 (identical, CPU float32), 0.7871552 and 0.8486394 (accelerator float16, within
5e-5 of the values above). The paper's cross-detector table is computed from those reruns.

The 500-document rows are not scored on the same documents as the DetectGPT and judge runs: the
Binoculars subsample used a seeded permutation that preserves the class proportions of the full set
(227 synthetic of 500), whereas DetectGPT and the judge use a class-balanced 500. A first run reported
0.834 at GPT-2 scale on 500 documents; it came from a runner revision that was edited the same day and
not retained. The packaged runner gives 0.774 on the same documents, two independent implementations
agree on 0.774, and the superseded file is kept under `results/binoculars/superseded/` so the
discrepancy stays auditable.

## DetectGPT

The first DetectGPT runs used a GPT-2 124M scorer, a T5-small perturber and 25 perturbations, giving
0.660 in domain and 0.653 out of domain (`historical/results/`). They fixed no torch seed, so they
are not bit-reproducible. `detectgpt_perturbation_budget.py` never completed a run.
`detectgpt_configurable_scorer.py` exposes scorer, perturber, budget, subset size and selection rule
as flags and fixes a torch seed.

The completed runs are in `experiments/`: `detectgpt_per_document.py` at 25 and at the prescribed 100
perturbations, on the same class-balanced 500 documents, with every document's perturbations seeded
from its id. They give 0.6429 and 0.6483, and those are the values the paper reports.

## LLM judge

`results/llm_judge/llm_judge_ood_500.json` is a first Qwen2.5-32B-Instruct run on 500 out-of-domain
documents: AUROC 0.797, with a judge-score-to-word-count correlation of -0.076. Its prompt and
per-document scores were not retained, so it cannot be recomputed. Two annotations inside it are
wrong and are documented rather than edited: its `shipped_context.detectgpt_ood` value of 0.486 is the
in-domain Binoculars number, not a DetectGPT result, and its note describes the subset as the one
Binoculars used, which cannot hold, since the Binoculars subsample has 227 synthetic rows.

The judge row in the paper comes from a second run, `experiments/scripts/llm_judge_per_document.py`,
with the prompt and one score per document released: AUROC 0.8165.

## Contamination and stratification

`contamination_robustness.py` fixes one operating point by Youden's J on pooled out-of-fold
predictions (threshold 0.3478, pooled AUROC 0.98837) and reads precision, recall and F1 within each
contamination level. It evaluates the documents carrying each contamination label in the
9,462-document in-domain set, not the 500-row split files, so the per-level n is 228 to 396. The clean
level is absent because it contains no synthetic documents, which leaves AUROC and precision
undefined.

`stratified_oof.py` produces pooled out-of-fold predictions and breaks them down by contamination
level and by source model, at overall AUROC 0.9885 on 9,462 documents. It intersects the five feature
caches into an unordered `set` and builds its table by iterating it, so the row order depends on
Python's per-process string hashing, which changes which seed groups land in which fold and which rows
the XGBoost `subsample` draw takes. Six runs gave pooled out-of-fold AUROC between 0.9884 and 0.9887;
the shipped 0.9885 sits inside that spread. Small strata move more: the Phi3-Mini row spans 0.011 and
the 5%-contamination cell, which has 10 synthetic documents, spans 0.018. The ranking the paper reads
off the table holds in every run. `run_imported_runner.py` pins `PYTHONHASHSEED`, and with it pinned
the runs are identical to the last digit. `contamination_robustness.py` was re-run the same way and
reproduced its shipped file exactly (`results/imported_runs/`).

## CAP Step 2

CAP Step 2 removes document length from each feature by linear regression and re-runs the classifier
on the residuals. `historical/results/length_confound_analysis.json` reports 0.9643 for that step, and
`python -m webmix evaluate-cached` reports 0.8978 on the same 9,462 documents, the same 19 cached
features and the same XGBoost settings. `residualization_protocol.py` measures where the difference
comes from, one choice at a time:

| cell | mean over folds | pooled out-of-fold |
|---|---|---|
| all 19 features, no residualization | 0.98835 | 0.98829 |
| residualized on raw word count, regression fitted on all rows | 0.96340 | 0.96330 |
| residualized on raw word count, fitted on training rows only | 0.96324 | 0.96317 |
| residualized on log word count, fitted on all rows | 0.91070 | 0.91063 |
| residualized on log word count, fitted on training rows only | 0.90985 | 0.90971 |
| 219 to 240 word band, no residualization, 763 documents | 0.89009 | 0.89159 |

The historical value is not an error: the recomputation gives 0.96340, and three shuffled row orders
give 0.96432, 0.96360 and 0.96356, so 0.9643 sits inside the spread that the original script's
unordered `set` iteration produces. The original script fits the length regression on every row
including the held-out ones, which is a leak worth 0.0002. The difference is made of the functional
form, 0.053 between raw and log word count, and the grouping rule, a further 0.012 between seed-id
groups and the connected components the package builds. The amount of non-length signal this step
reports therefore depends on an assumption, which is why the paper gives the range and reads Step 2 as
an upper bound. A length-matched subset has no such dependence: the historical 0.8943 recomputes at
0.8901 with a fold standard deviation of 0.0319 on 763 documents.

Four limitations bound that comparison, and the script's docstring lists them: the feature values
come from the shipped caches rather than fresh extraction, both protocols fit `StandardScaler` on all
rows, `GroupKFold` here is unshuffled so its folds differ in size, and the row order of the original
run cannot be recovered, only sampled.

## Running these

There are two kinds of script here and they are launched differently.

**Written for the audit.** These take arguments, resolve paths against the package root and run from
it directly. They need only the packages in the top-level `requirements.txt`:

```
python audit/scripts/ablation_grouped.py              # both fold rules; --protocol picks one
python audit/scripts/duplicate_text_leakage.py
python audit/scripts/residualization_protocol.py      # CAP Step 2 under four protocols
python audit/scripts/ood_bootstrap_ci.py
python audit/scripts/corpus_depth_stats.py
python audit/scripts/make_length_confound_figure.py   # needs matplotlib
python audit/scripts/make_ood_domain_figure.py        # needs matplotlib
```

**Imported from the original experiments.** These are kept byte-identical to the scripts as they were
run, apart from sanitization of comments, so `historical/provenance.json` can vouch for them. They
hardcode the working layout of the original tree, so a wrapper supplies it: it symlinks the inputs,
runs the script in a scratch directory and copies out whatever the run produced.

```
pip install -r audit/requirements.txt      # adds pandas, which these runners use
python audit/run_imported_runner.py audit/scripts/stratified_oof.py
python audit/run_imported_runner.py audit/scripts/contamination_robustness.py
#   the wrapper pins PYTHONHASHSEED=0; pass --hash-seed random to see the variation described above
python audit/run_imported_runner.py audit/scripts/r1_corrected_scale.py
python audit/run_imported_runner.py audit/scripts/r1_bootstrap_ci.py
```

The scripts that score text with a language model also need torch 2.0.1+cpu and transformers 4.35.2,
and download weights on first use. Their default `--out` paths point at the original layout, so give
an explicit one:

```
python audit/scripts/binoculars_scale_ladder.py --observer gpt2 --performer gpt2-medium \
    --subset 0 --out audit/results/binoculars/rerun_gpt2_pair_full1478.json
python audit/scripts/binoculars_independent_verifier.py \
    --out audit/results/binoculars/rerun_verifier_subset500.json
python audit/scripts/detectgpt_configurable_scorer.py --scorer gpt2 --n-perturb 25 \
    --subset 500 --out results/detectgpt/detectgpt_25.json
```

Timing, on eight idle cores. The ablation and duplicate-leakage scripts fit gradient-boosted trees
repeatedly and are the slowest CPU jobs here, a few minutes per configuration; the ablation has eleven
configurations per protocol. The Binoculars full-set run scores 1,478 documents through two language
models and takes about an hour on a CPU. Running two of these at once on one machine makes both
several times slower, since each already uses every core.
