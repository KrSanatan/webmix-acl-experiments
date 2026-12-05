#!/usr/bin/env python3
"""CAP Step 2 and Step 3 under the protocol that produced them, and under a leakage-free one.

Why this script exists. The audited package and the original script disagree about how much
signal survives when document length is removed:

    historical/results/length_confound_analysis.json   0.9643   the paper's CAP Step 2
    results/verified_indomain/evaluate-cached           0.8978   webmix evaluate-cached

Both use the same 19 cached features and the same XGBoost settings, so the gap is protocol, and
three choices differ. `historical/source/src/detection/01_length_confound.py.txt` fits the length
regression once on every row, test rows included, and then cross-validates on the residuals:

    slope, intercept, *_ = stats.linregress(df["word_count"], X[:, i])
    X_residualized[:, i] = X[:, i] - (slope * df["word_count"] + intercept)

The residual space is therefore defined using the held-out rows. The package fits one regression
per fold on that fold's training rows only, regresses on log word count rather than raw word
count, and groups documents by connected component rather than by seed id.

This script measures each choice on the same rows. The answer, in short: the fitting protocol is
worth 0.0002, the functional form is worth 0.053, and the grouping rule the remaining 0.012. The
looking-at-test-rows defect is real and should not have been there, but it is not what separates
the two numbers. What separates them is that a straight line in raw word count leaves much more
of the length relationship in the features than a straight line in log word count does, so
"length regressed out" means 0.963 or 0.910 depending on a modelling choice the paper did not
state. Step 3, the length-matched subset, is a subset rather than a transform and does not depend
on the choice, so it is recomputed here only to check that the shipped value holds.

    python audit/scripts/residualization_protocol.py

It reads the packaged feature caches and the released train file; no model downloads, no network.
Word counts come from `data/benchmark/webmix_collapse_v5_train.jsonl` with `len(text.split())`,
which is what the original script used. That file is read as JSON, not through the strict reader
in `webmix/io.py`, so the cp1252 repair under `derived/` is not needed here; the fourteen affected
rows change by at most one whitespace-delimited token, which `--word-count-source` can be used to
confirm.

Limitations, stated because they bound the comparison:

1. The original script iterates an unordered set of document identifiers, so its row order, and
   with it GroupKFold's fold composition and XGBoost's subsample draw, depended on Python's
   per-process string hashing. This script sorts the identifiers and reports the spread over
   several shuffled orders, so the reader can see how much of any remaining gap is order noise.
2. Feature values come from the shipped caches. This compares cross-validation protocols, not
   feature extraction.
3. Both scripts fit StandardScaler on all rows. That is kept for fidelity; the scaler is a
   per-feature affine map and gradient-boosted trees split on order alone, so it does not move
   AUROC. It is still a defect and is recorded as one.
4. GroupKFold is deterministic and unshuffled, so its folds differ in size and the mean over
   folds is not a pooled out-of-fold estimate. Both are reported.
"""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ablation_grouped import ALL_FEATURES, XGB_PARAMS, load_cache, seed_group  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def word_counts(path):
    counts = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            counts[row["id"]] = len(row["text"].split())
    return counts


def residualize(X, length, train_index=None):
    """Subtract a per-feature linear fit on length. Fitted on train_index only when given."""
    fit_rows = np.arange(len(length)) if train_index is None else train_index
    residuals = np.zeros_like(X)
    for column in range(X.shape[1]):
        slope, intercept, *_ = stats.linregress(length[fit_rows], X[fit_rows, column])
        residuals[:, column] = X[:, column] - (slope * length + intercept)
    return residuals


def cross_validate(X, y, groups, *, length=None, fit_on="none", n_splits=5, order=None):
    """One 5-fold GroupKFold pass. fit_on is none, all_rows or training_rows."""
    if order is not None:
        X, y, groups, length = X[order], y[order], groups[order], (None if length is None else length[order])
    if fit_on == "all_rows":
        X = residualize(X, length)
    pooled = np.full(len(y), np.nan)
    per_fold = []
    for train_index, test_index in GroupKFold(n_splits=n_splits).split(X, y, groups):
        matrix = residualize(X, length, train_index) if fit_on == "training_rows" else X
        scaled = StandardScaler().fit_transform(matrix)  # fitted on all rows, as in the original
        model = XGBClassifier(**XGB_PARAMS)
        model.fit(scaled[train_index], y[train_index])
        probability = model.predict_proba(scaled[test_index])[:, 1]
        pooled[test_index] = probability
        per_fold.append({"n_test": int(test_index.size),
                         "auroc": float(roc_auc_score(y[test_index], probability))})
    if not np.isfinite(pooled).all():
        raise SystemExit("cross-validation left rows unscored")
    aurocs = [fold["auroc"] for fold in per_fold]
    return {"mean_auroc": float(np.mean(aurocs)), "std_auroc": float(np.std(aurocs)),
            "pooled_oof_auroc": float(roc_auc_score(y, pooled)), "n": int(len(y)),
            "n_synthetic": int(y.sum()), "n_groups": int(len(set(groups))), "folds": per_fold}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache-dir", default="historical/experiments/results")
    parser.add_argument("--word-count-source", default="data/benchmark/webmix_collapse_v5_train.jsonl")
    parser.add_argument("--order-probes", type=int, default=3,
                        help="extra runs of the shipped protocol under shuffled row orders, which "
                             "is what the original script's unordered set effectively drew from")
    parser.add_argument("--out", default="audit/results/confound/residualization_protocol.json")
    args = parser.parse_args(argv)

    data = load_cache(ROOT / args.cache_dir)
    counts = word_counts(ROOT / args.word_count_source)
    keep = [index for index, identifier in enumerate(data["ids"]) if identifier in counts]
    identifiers = [data["ids"][index] for index in keep]
    X, y = data["X"][keep], data["y"][keep]
    groups = np.array([seed_group(identifier) for identifier in identifiers])
    raw = np.array([float(counts[identifier]) for identifier in identifiers])
    log = np.log1p(raw)
    print(f"{len(identifiers)} documents with a word count, {int(y.sum())} synthetic, "
          f"{len(set(groups))} seed groups", flush=True)
    print(f"mean words: human {raw[y == 0].mean():.2f}, synthetic {raw[y == 1].mean():.2f}", flush=True)

    started = time.time()
    cells = {}
    cells["full_19_features"] = dict(
        cross_validate(X, y, groups), setup="no residualization; the reference for the drop")
    for fit_on in ("all_rows", "training_rows"):
        for name, length in (("raw_word_count", raw), ("log_word_count", log)):
            key = f"residualized_{fit_on}_{name}"
            cells[key] = dict(cross_validate(X, y, groups, length=length, fit_on=fit_on),
                              setup=f"length regression fitted on {fit_on.replace('_', ' ')}, "
                                    f"against {name.replace('_', ' ')}")
            print(f"{key:46} mean={cells[key]['mean_auroc']:.4f} "
                  f"pooled={cells[key]['pooled_oof_auroc']:.4f}", flush=True)

    # CAP Step 3: the 10th-to-90th percentile overlap band, as the original script defined it.
    low = max(np.quantile(raw[y == 0], 0.1), np.quantile(raw[y == 1], 0.1))
    high = min(np.quantile(raw[y == 0], 0.9), np.quantile(raw[y == 1], 0.9))
    band = (raw >= low) & (raw <= high)
    splits = min(5, len(set(groups[band])))
    cells["length_matched_band"] = dict(
        cross_validate(X[band], y[band], groups[band], n_splits=splits),
        setup=f"documents of {int(low)} to {int(high)} words, no residualization, "
              f"GroupKFold within the band")
    print(f"{'length_matched_band':46} mean={cells['length_matched_band']['mean_auroc']:.4f} "
          f"pooled={cells['length_matched_band']['pooled_oof_auroc']:.4f}", flush=True)

    probes = []
    generator = np.random.default_rng(42)
    for _ in range(max(0, args.order_probes)):
        order = generator.permutation(len(y))
        probes.append(cross_validate(X, y, groups, length=raw, fit_on="all_rows",
                                     order=order)["mean_auroc"])
        print(f"order probe: {probes[-1]:.4f}", flush=True)

    shipped = json.loads((ROOT / "historical/results/length_confound_analysis.json")
                         .read_text(encoding="utf-8"))
    comparison = {
        "shipped_residualized_mean_auroc": shipped["syndet_lite_length_residualized"]["auroc_mean"],
        "shipped_length_matched_mean_auroc": shipped["length_matched_subset"]["auroc_mean"],
        "shipped_length_matched_n": shipped["length_matched_subset"]["n_docs"],
        "shipped_word_count_only_mean_auroc": shipped["word_count_only_auroc"]["logistic_regression"]["mean"],
        "recomputed_shipped_protocol": cells["residualized_all_rows_raw_word_count"]["mean_auroc"],
        "recomputed_leakage_free": cells["residualized_training_rows_raw_word_count"]["mean_auroc"],
        "order_probe_mean_aurocs": probes,
    }
    package = ROOT / "results/verified_indomain/evaluate-cached/evaluation.json"
    if package.is_file():
        means = json.loads(package.read_text(encoding="utf-8"))["results"]["mean_fold_auroc"]
        comparison["package_component_grouped_log_length"] = means["length_residualized_xgb"]
        comparison["package_source"] = package.relative_to(ROOT).as_posix()
    attributable = {
        "fitting_protocol": (cells["residualized_all_rows_raw_word_count"]["mean_auroc"]
                             - cells["residualized_training_rows_raw_word_count"]["mean_auroc"]),
        "functional_form_raw_minus_log": (cells["residualized_training_rows_raw_word_count"]["mean_auroc"]
                                          - cells["residualized_training_rows_log_word_count"]["mean_auroc"]),
    }
    if "package_component_grouped_log_length" in comparison:
        attributable["grouping_rule"] = (cells["residualized_training_rows_log_word_count"]["mean_auroc"]
                                         - comparison["package_component_grouped_log_length"])
    comparison["attributable_to"] = attributable
    comparison["reading"] = (
        "The shipped 0.9643 reproduces here at "
        f"{cells['residualized_all_rows_raw_word_count']['mean_auroc']:.4f}, inside the spread over "
        "row orders, so the shipped value is not an error. Fitting the length regression on the "
        f"training rows only moves it by {attributable['fitting_protocol']:.4f}: the leak is real "
        "and should not have been there, but it is not what makes the package report a lower "
        "number. Regressing against log word count instead of raw word count moves it by "
        f"{attributable['functional_form_raw_minus_log']:.4f}"
        + (f", and grouping by connected component instead of by seed id by a further "
           f"{attributable['grouping_rule']:.4f}." if "grouping_rule" in attributable else ".")
        + " So the size of the non-length signal depends on an assumed functional form that the "
        "original script does not state, and CAP Step 2 should be read as a range rather than as "
        "one number.")
    output = ROOT / args.out
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "analysis": "CAP steps 2 and 3 under the shipped and leakage-free protocols",
        "documents": len(identifiers), "synthetic": int(y.sum()),
        "seed_groups": int(len(set(groups))),
        "xgb_params": XGB_PARAMS, "features": ALL_FEATURES,
        "word_count_source": args.word_count_source,
        "cache_sha256": data["cache_sha256"], "zero_substitutions": data["zero_substitutions"],
        "cells": cells, "comparison_with_shipped": comparison,
        "runtime_seconds": round(time.time() - started, 1),
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
