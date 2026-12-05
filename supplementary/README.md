# WebMix-Collapse: supplementary material

Data, code and results for the ICLR 2027 submission *WebMix-Collapse: A Rewrite Benchmark for
Sizing the Length Confound in Short-Form Synthetic-Text Detection*.

This package is anonymous. It contains no author names, affiliations, institutional hostnames,
credentials or private URLs. If anything in it identifies the authors, that is a packaging defect.

Everything the paper reports can be checked from this archive without network access, except the
steps that download language-model weights, which are marked as such below.

## Quick start

    pip install -r requirements.txt
    python -m pytest -q                       # 31 tests, no data needed
    bash reproduce.sh                         # CPU only; regenerates the locally reproducible numbers

`reproduce.sh` prints a wall-clock estimate per step and ends with a list of what it does not
regenerate and why. Verified with Python 3.10.12 on Linux x86-64; the tests and the `experiments/`
analyses also run under Python 3.11. Use the versions pinned in `requirements.txt` (numpy 1.26.4,
scipy 1.14.1, scikit-learn 1.5.2, xgboost-cpu 2.1.4) if you want to diff digit for digit: a numpy or
scipy upgrade moves the in-domain figures in the fourth decimal place.

## Layout

```
data/                  the corpus: 20 files, 10,668 benchmark documents plus the seed pool, the six
                       contamination splits, the out-of-domain sets and the reversed-length split
data/croissant.json    Croissant 1.0 record with a SHA-256 digest for each of the 20 files
webmix/                the audited package: strict IO, grouping, folds, features, evaluation, CLI
tests/                 31 tests for the package
tools/                 scripts that write only to derived/ (two repairs and one join) and a result comparer
derived/               repaired and derived views of data/; data/ itself is never modified
results/               CLI output; ships audit.json and verified_indomain/ for diffing
experiments/           the detector reruns with one score per document, the CAP computation, and
                       every analysis in the paper that reads those scores (see experiments/README.md)
audit/                 scripts and results for the benchmark-level numbers: ablation,
                       duplicates, residualization, contamination, stratification, R1, Binoculars
historical/            result files and source copies from the original experiments, shipped so the
                       paper's comparisons with them can be audited; not revalidated
```

## Where each result in the paper comes from

Every script below reads files in this archive and writes JSON next to its inputs. The analysis
scripts in `experiments/scripts/`, meaning everything there except the per-document detector runners,
are deterministic (seeded where they resample) and, run on the shipped inputs, reproduce the shipped
JSON files in `experiments/results/` exactly, apart from the recorded platform strings.

| Paper | Script | Result file |
|---|---|---|
| Section 3, corpus and length statistics; Appendix E | `python -m webmix audit`, `audit/scripts/corpus_depth_stats.py` | `results/audit.json`, `audit/results/corpus/depth_stats.json` |
| Sections 3.2 and 3.3, length by generator; Appendix G | `experiments/scripts/generator_length_check.py` | `experiments/results/generator_length_check.json` |
| Section 5.1, in-domain AUROC 0.987 | `python -m webmix folds`, `python -m webmix evaluate-cached` | `results/verified_indomain/` |
| Section 5.1 and Appendix K, duplicate text | `audit/scripts/duplicate_text_leakage.py` | `audit/results/ablation/duplicate_text_leakage.json` |
| Section 5.2, Table 1 (CAP) | `experiments/scripts/cap_cross_detector.py`, `bootstrap_cap_table.py`, `recompute_syndet_ood.py`, `recompute_original_gen.py` | `experiments/results/cap_cross_detector.json` and the files named after those scripts |
| Section 5.2 and Appendix C, CAP Step 2 variants | `audit/scripts/residualization_protocol.py` | `audit/results/confound/residualization_protocol.json` |
| Section 5.3 and Appendix U, CAP on every detector | `experiments/scripts/cap_cross_detector.py`, `cap_step4_cross.py` | `experiments/results/cap_cross_detector.json`, `cap_step4_cross.json` |
| Section 5.4, scale and DeepSeek-R1; Appendices J and P | `audit/scripts/r1_corrected_scale.py`, `r1_bootstrap_ci.py`, `stratified_oof.py` (through `audit/run_imported_runner.py`) | `audit/results/r1/`, `audit/results/stratified/` |
| Section 5.4 and Appendix AA, rewrite depths 2 to 5 | `experiments/scripts/depth_evaluation.py` | `experiments/results/depth_evaluation.json` |
| Section 5.5, out of domain; Appendices D, W, Y | `experiments/scripts/recompute_syndet_ood.py`, `ood_common_rows.py`, `operating_points.py`, `cap_step4_cross.py` | the files named after those scripts in `experiments/results/` |
| Section 5.6 and Appendix U.1, reversed-length split | `experiments/scripts/recompute_original_gen.py`, `inversion_zero_shot.py` | `experiments/results/recompute_original_gen.json`, `inversion_zero_shot.json` |
| Appendix L, signal ablation | `audit/scripts/ablation_grouped.py` | `audit/results/ablation/` |
| Appendix O, contamination levels | `audit/scripts/contamination_robustness.py` (through the runner) | `audit/results/contamination/contamination_robustness.json` |
| Appendix T, Binoculars, DetectGPT, Fast-DetectGPT, judge | the per-document runners in `experiments/scripts/` | `experiments/results/raw/`, `experiments/results/scores/` |
| Appendix V, the four feature implementations | `experiments/scripts/verify_syndet_features.py`, `recompute_syndet_ood.py` | `experiments/results/verify_syndet_features.json`, `recompute_syndet_ood.json` |
| Appendix X, protocol robustness | `experiments/scripts/protocol_robustness.py` | `experiments/results/protocol_robustness.json` |
| Appendix AB, per-signal OOD | `experiments/scripts/recompute_syndet_ood.py` | `experiments/results/recompute_syndet_ood.json` |
| Figures 1 and 2 | `experiments/scripts/make_paper_figures.py` | prints every value it draws |

`experiments/scripts/check_cap_table.py` reads the cross-detector CAP table out of the paper's LaTeX
source and fails if any cell does not round to the value in `cap_cross_detector.json`.

`RESULTS_MANIFEST.json` records, for the benchmark-level numbers and for every historical file the
paper compares against, the source file, the script and an evidence status.

## Evidence status

Result files imported from the original experiments carry an `evidence_status` string, defined once
in `historical/provenance.json`:

| status | meaning |
|---|---|
| `local_cpu_reproduced` | re-run on CPU float32 and reproduced to the printed precision |
| `local_cpu_deterministic` | one deterministic CPU float32 pass with a retained log, not re-run |
| `local_cpu_run_order_dependent` | re-run on CPU, but the script's row order depends on Python's per-process string hashing, so the value moves between runs; the shipped value sits inside the measured spread |
| `schema_variant_single_run` | one CPU pass from a script revision whose output schema differs from the packaged runner |
| `accelerator_single_run_not_retained` | one accelerator run whose per-document scores were not kept |
| `superseded_earlier_run` | superseded by the later run in the parent directory, kept for auditability |
| `superseded_not_reproducible` | produced by a runner revision that was not retained; kept only so the discrepancy is auditable |

Every detector number the paper builds on now has per-document scores. The Binoculars ladder, both
Fast-DetectGPT rungs, DetectGPT at 25 and 100 perturbations and the Qwen2.5-32B judge were re-run with
one score per document written to disk (`experiments/results/raw/`), and the CAP table is computed from
those scores. The GPT-2 Binoculars pair and both Fast-DetectGPT rungs are CPU float32 runs with no
sampling, so they repeat without an accelerator; a repeat of the GPT-2 Fast-DetectGPT rung on a second
machine gave the same AUROC to every digit, with per-document scores within 2e-5. The GPT-2-large and Falcon-7B Binoculars pairs ran in float16 on an accelerator
and agree with the earlier single runs to within 5e-5. DetectGPT samples its perturbations; the
reruns seed each document from its id, so they are repeatable, but they do not reproduce the unseeded
first run exactly (0.643 against 0.653 at 25 perturbations, Appendix T). The judge rerun uses a
released prompt and reads a probability rather than parsing text; it is an independent measurement
(0.817), not a reproduction of the first run (0.797), whose prompt was not kept.

## Known defects in the released data

`python -m webmix audit` reports 1,713 validation issues. They are two specific defects, documented
rather than repaired in place, because `data/` has to stay byte-identical for the digests in
`data/croissant.json` to keep verifying.

1. **1,599 rows with no `id`**, all in `data/ood_v2/ood_multigen_llama8b.jsonl` (799) and
   `data/ood_v2/ood_multigen_qwen3b.jsonl` (800). They duplicate the synthetic halves of the
   corresponding `ood_eval_*` files, which do carry IDs. `python tools/repair_missing_ids.py` writes
   an ID-bearing view to `derived/ood_v2_ids/` by exact text match, and fails closed rather than
   guessing. Prefer the `ood_eval_*` files.
2. **114 rows whose text contains cp1252 mojibake control characters**, across 14 files. The strict
   reader rejects them. `python tools/repair_mojibake_text.py` reverses the mis-decode into copies
   under `derived/text_repair/`, lists each of its 459 substitutions and 13 removals, and refuses to
   write unless only the `text` field changed and the partition of documents by normalized text is
   unchanged, so the connected components and the fold assignment are unaffected. `reproduce.sh`
   reads the repaired copies.

Two further properties change how the corpus should be used:

3. **679 pairs of byte-identical human documents** sit inside the 9,462-document in-domain set, each
   published under two IDs. ID-derived grouping puts the two copies in different groups, so 523 pairs
   straddle a fold boundary under 5-fold GroupKFold. The `webmix` package merges identical text into
   one component, so `python -m webmix evaluate-cached` is not affected. The effect is about 0.001
   AUROC (Appendix K).
4. **The six contamination splits are not disjoint.** Their 3,000 rows cover 2,048 distinct
   documents, 773 of which appear in more than one split. See `data/README.md` and Appendix N.

## Reproducibility limits

* CPU float32 runs reproduce digit for digit. Accelerator runs of the same code reproduce to about
  1e-5, because reduction order and float16 accumulation differ.
* XGBoost with several threads is not bit-deterministic across machines with different core counts.
  Where a number needed to be exact, the runner fixes the thread count and says so.
* The trained XGBoost booster and the RoBERTa and DeBERTa checkpoints are not included. Every
  ensemble number is recomputed from the released feature caches, and the transformer numbers are
  read from their stored metrics (Appendices H and I give the training settings).
* Four of the nineteen features are computed by a spaCy parse whose model version was not recorded,
  so they cannot be re-extracted exactly. Every recomputed result is reported for all nineteen
  features and for the fifteen that verify (Appendix V).

## Deliberate exclusions

* The serialized classifier from the original experiments is not included: shipping a pickle a
  reader is invited to load is a security problem, and everything it was used for is recomputed
  from the features.
* The original figure script is not included; it read paths that exist only on the original
  machine. Both figures are redrawn by `experiments/scripts/make_paper_figures.py` from result files
  in this archive.

## License

Our code, the generated documents and all metadata are released under CC BY 4.0 (`LICENSE`). The
human documents come from C4 and keep C4's ODC-BY terms; the out-of-domain human documents keep the
terms of AG News, Amazon Reviews, DBpedia and IMDb. `DATA_LICENSE.md` says which file falls under
which.
