# The in-domain path, run from this artifact

These two directories are the output of steps 2 to 4 of `reproduce.sh`, run before the release. They
are here so the claim that the package's own driver script produces the in-domain numbers can be
checked by diffing rather than taken on trust.

```
python tools/repair_mojibake_text.py

python -m webmix folds --cached-intersection \
    --train  derived/text_repair/benchmark/webmix_collapse_v5_train.jsonl \
    --master derived/text_repair/benchmark/webmix_collapse_v5_master.jsonl \
    --seed-corpus derived/text_repair/seed/seed_corpus.jsonl \
    --output-dir results/verified_indomain/folds

python -m webmix evaluate-cached \
    --train  derived/text_repair/benchmark/webmix_collapse_v5_train.jsonl \
    --master derived/text_repair/benchmark/webmix_collapse_v5_master.jsonl \
    --seed-corpus derived/text_repair/seed/seed_corpus.jsonl \
    --output-dir results/verified_indomain/evaluate-cached
```

The three flags point at the repaired copies because 114 released rows carry cp1252 mojibake in the
C1 control range and `webmix/io.py` raises on the first one. The lineage file needs no flag: it has
no affected rows. Nothing here reads or writes `data/`.

## What the run says

9,462 documents with complete cached features, 5,295 human and 4,167 synthetic, in 3,855 connected
components. Fold assignment is `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`
over the components; the manifest records `signature_sha256`
`a99697e38b3aef4f356a45745cbb49399b653fe45f32fc1c5ffb4e0a91ecc9b1` and every fold check reports an
empty intersection on IDs, components and normalized-text hashes.

| cell | mean over 5 folds | pooled out-of-fold |
|---|---|---|
| all 19 features, XGBoost | 0.98711 | 0.98688 |
| log word count alone, logistic | 0.94215 | 0.94183 |
| length-residualized, regression fitted per fold on training rows | 0.89780 | 0.89757 |

and on the 219 to 240 word shared band, which restricts both training and held-out rows to the band
and refits on the same fold IDs (763 documents, 467 human, 296 synthetic):

| cell | mean over 5 folds | pooled out-of-fold |
|---|---|---|
| all 19 features | 0.87966 | 0.88271 |
| log word count alone | 0.54543 | 0.53656 |
| length-residualized | 0.87842 | 0.88051 |

How these relate to the paper. The paper's in-domain headline is 0.9883, which is the seed-id
grouping of `audit/scripts/ablation_grouped.py`. The package merges documents that share
normalized text, and along lineage edges, into one component, so its full-model figure is 0.9871.
The difference is the duplicate-text leakage measured in
`audit/results/duplicates/duplicate_text_leakage.json` and reported in Section 5.1: about
0.001 AUROC. The length-only 0.9422 matches the paper's 0.942 and
`historical/results/length_confound_analysis.json`'s 0.94206. The length-residualized 0.8978 is not
the paper's CAP Step 2 value of 0.9643 and is not meant to be; the two protocols differ, and
`audit/scripts/residualization_protocol.py` separates the reasons. The short version is
that residualizing against log word count instead of raw word count is worth 0.053 of that gap,
component grouping a further 0.012, and the original script's habit of fitting the length
regression on the held-out rows only 0.0002.

## Reproducing it

The environment has to be the pinned one in `requirements.txt`: Python 3.10.12, numpy 1.26.4, scipy
1.14.1, scikit-learn 1.5.2, xgboost-cpu 2.1.4, joblib 1.6.0, threadpoolctl 3.7.0, on Linux x86-64
with glibc 2.35. `evaluation.json` records all of that under `environment`, along with the SHA-256
of every input and of every source file in `webmix/`. numpy 2.2.6 with scipy 1.15.3 moves the
full-model AUROC to 0.98847, which is enough to make a digit-for-digit diff fail while changing no
conclusion.

Under that environment the sequence repeats exactly. Both steps were run twice into separate output
directories and `diff -r` reported no difference in any of the nine files, including
`evaluation.json`, which carries no timestamp for that reason. Thread count does not change the
numbers: a third run with `OMP_NUM_THREADS` and `MKL_NUM_THREADS` set to 1 gave identical metrics
and identical per-document out-of-fold predictions, and differed from the shipped output only in the
recorded `environment.thread_environment` block and therefore in the `fold_manifest_sha256` computed
over `folds.json`. The runner pins XGBoost's `n_jobs` at 2 rather than -1, which is what keeps a
machine's core count out of the result.

The location of the tree does not change the numbers either. The release archive was extracted to a
scratch directory, the repair, fold and evaluation steps were run there, and all three outputs
diffed clean against the copies here, so nothing in these files records an absolute path.

To check a fresh run:

```
diff -r results/verified_indomain/folds          <your folds output dir>
diff -r results/verified_indomain/evaluate-cached <your evaluate-cached output dir>
```

`folds.json`, `grouping.json` and `feature_coverage.json` appear in both directories and are
byte-identical between them, because `evaluate-cached` rebuilds the manifest rather than trusting a
file on disk. A difference confined to `environment` means a version skew and is worth reading
before anything else.

## What this does not verify

The feature values themselves. `evaluate-cached` reads the five cached signal files under
`historical/experiments/results/`, which were produced before this package existed and carry no
hash of the text they were computed from; `feature_coverage.json` restates that warning. So this is
a check that the evaluation protocol in `webmix/` is deterministic and produces the reported
numbers from those caches, not a check that the caches are correct. The two figures that depend on
fresh extraction, `evaluate-master` and `evaluate-lexical`, are separate commands and are not part
of this directory.
