#!/usr/bin/env python3
"""Signal ablation under both cross-validation protocols, from the shipped feature caches.

Why this script exists. Two artifacts from the original experiments report an in-domain
AUROC for the same 19 features, the same XGBoost settings and the same 9,462 documents,
and they disagree:

    classifier_results.json   0.9885   5-fold GroupKFold, grouped by seed id
    ablation_results.json     0.9810   5-fold StratifiedKFold(shuffle=True), ungrouped

The original analysis took its headline in-domain number and its whole ablation table from
the second artifact while both captions described GroupKFold. With StratifiedKFold a human
seed and its rewrites can land on opposite sides of a fold boundary, which is exactly the
leakage the paper says it controls, so the fold rule was the obvious explanation.

Running both protocols on the released caches shows it is not the explanation. Grouped gives
0.9883 and ungrouped 0.9880 for the full model, so the fold rule is worth about 0.0003 here,
and the 0.9810 in ablation_results.json is not reproducible from the released caches by the
script that wrote it. Varying XGBoost's tree method across hist, exact and approx does not
close the gap either (0.9880, 0.9882, 0.9883). The per-configuration differences are not in
one direction, which is the signature of different feature values rather than a different
fold rule: Only_S1 is 0.752 in the shipped file against 0.832 here, while Only_S5 is 0.906
against 0.834. The likeliest cause is an earlier version of the feature caches, which was not
recorded. The paper reports the recomputed table and states the discrepancy (Appendix L).

It reads the packaged feature caches only; no text, no model downloads, no network.

    python audit/scripts/ablation_grouped.py \
        --cache-dir historical/experiments/results \
        --out audit/results/ablation/ablation_both_protocols.json

Limitations, stated because they bound the comparison:

1. Both original scripts fit StandardScaler on all rows before cross-validation. That is
   reproduced here for fidelity. The scaler is a per-feature affine map and gradient-boosted
   trees split on order alone, so it does not move AUROC; it is still recorded as a defect.
2. Feature values come from the shipped caches, so this reproduces the cross-validation
   protocol, not the feature extraction.
3. GroupKFold is deterministic and unshuffled, so its folds are unequal in size and the mean
   over folds is not a pooled out-of-fold estimate. Both are reported.
"""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SIGNALS = {
    "S1_Perplexity": ["ppl_mean", "ppl_variance", "ppl_skewness", "ppl_kurtosis"],
    "S2_Lexical": ["lex_ttr", "lex_hapax_ratio", "lex_yules_k", "lex_bigram_entropy"],
    "S3_Burstiness": ["burst_mean_burstiness", "burst_vocab_concentration", "burst_topic_coherence"],
    "S4_Syntactic": ["syn_depth_mean", "syn_depth_var", "syn_dep_dist_mean", "syn_sent_len_var"],
    "S5_Similarity": ["sim_compression_ratio", "sim_trigram_repetition", "sim_para_sim_mean", "sim_para_sim_max"],
}
ALL_FEATURES = [name for group in SIGNALS.values() for name in group]
CACHE_FILES = {
    "S1_Perplexity": "signal1_perplexity.jsonl",
    "S2_Lexical": "signal2_lexical.jsonl",
    "S3_Burstiness": "signal3_burstiness.jsonl",
    "S4_Syntactic": "signal4_syntactic.jsonl",
    "S5_Similarity": "signal5_similarity.jsonl",
}
XGB_PARAMS = dict(n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.8,
                  colsample_bytree=0.8, eval_metric="logloss", random_state=42, n_jobs=-1)


def seed_group(document_id):
    """The grouping rule used by the original classifier script: seed id, rewrites included."""
    parts = document_id.split("_")
    if document_id.startswith("syn_") and len(parts) >= 3:
        return f"{parts[1]}_{parts[2]}"
    if document_id.startswith("c4_") and len(parts) >= 2:
        return f"{parts[0]}_{parts[1]}"
    return document_id


def load_cache(cache_dir):
    cache_dir = Path(cache_dir)
    per_signal, digests = {}, {}
    for signal, filename in CACHE_FILES.items():
        path = cache_dir / filename
        if not path.is_file():
            raise SystemExit(f"missing feature cache: {path}")
        digests[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
        rows = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                rows[row["id"]] = row
        per_signal[signal] = rows
    shared = set(per_signal["S1_Perplexity"])
    for signal in list(SIGNALS)[1:]:
        shared &= set(per_signal[signal])
    identifiers = sorted(shared)

    matrix = np.zeros((len(identifiers), len(ALL_FEATURES)), dtype=float)
    labels, groups, replaced = [], [], 0
    for index, identifier in enumerate(identifiers):
        labels.append(int(per_signal["S1_Perplexity"][identifier]["is_synthetic"]))
        groups.append(seed_group(identifier))
        column = 0
        for signal, features in SIGNALS.items():
            row = per_signal[signal][identifier]
            for feature in features:
                value = row.get(feature, None)
                # The original scripts substituted 0.0 for missing and NaN values. Kept, and counted.
                if value is None or not np.isfinite(float(value)):
                    value, replaced = 0.0, replaced + 1
                matrix[index, column] = float(value)
                column += 1
    return {"ids": identifiers, "X": matrix, "y": np.asarray(labels), "groups": np.asarray(groups),
            "cache_sha256": digests, "zero_substitutions": replaced}


def fold_metrics(X, y, groups, protocol):
    scaler = StandardScaler().fit(X)  # Fitted on all rows, as in the original scripts.
    scaled = scaler.transform(X)
    if protocol == "groupkfold_by_seed":
        splitter = GroupKFold(n_splits=5).split(scaled, y, groups)
    else:
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(scaled, y)
    pooled = np.full(len(y), np.nan)
    per_fold = []
    for train_index, test_index in splitter:
        model = XGBClassifier(**XGB_PARAMS)
        model.fit(scaled[train_index], y[train_index])
        probability = model.predict_proba(scaled[test_index])[:, 1]
        pooled[test_index] = probability
        prediction = (probability >= 0.5).astype(int)
        per_fold.append({
            "n_test": int(test_index.size), "n_synthetic_test": int(y[test_index].sum()),
            "auroc": float(roc_auc_score(y[test_index], probability)),
            "f1": float(f1_score(y[test_index], prediction)),
            "precision": float(precision_score(y[test_index], prediction, zero_division=0)),
            "recall": float(recall_score(y[test_index], prediction)),
        })
    if not np.isfinite(pooled).all():
        raise SystemExit("cross-validation left rows unscored")
    summary = {f"mean_{key}": float(np.mean([f[key] for f in per_fold]))
               for key in ("auroc", "f1", "precision", "recall")}
    summary["std_auroc"] = float(np.std([f["auroc"] for f in per_fold]))
    summary["pooled_oof_auroc"] = float(roc_auc_score(y, pooled))
    summary["folds"] = per_fold
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache-dir", default="historical/experiments/results")
    parser.add_argument("--out", default="audit/results/ablation/ablation_both_protocols.json")
    parser.add_argument("--protocol", action="append", default=[],
                        choices=("groupkfold_by_seed", "stratifiedkfold_ungrouped"),
                        help="repeatable; default runs both, which is what the shipped result file "
                             "used, because the ungrouped values in "
                             "historical/results/ablation_results.json turned out not to be "
                             "reproducible and cannot stand in for that column.")
    args = parser.parse_args(argv)
    protocols = tuple(dict.fromkeys(args.protocol)) or ("groupkfold_by_seed", "stratifiedkfold_ungrouped")

    data = load_cache(args.cache_dir)
    X, y, groups = data["X"], data["y"], data["groups"]
    configurations = {"All_5_Signals": ALL_FEATURES}
    for signal, features in SIGNALS.items():
        configurations[f"No_{signal}"] = [f for f in ALL_FEATURES if f not in features]
        configurations[f"Only_{signal}"] = list(features)
    columns = {name: index for index, name in enumerate(ALL_FEATURES)}

    started = time.time()
    results = {}
    for protocol in protocols:
        results[protocol] = {}
        for name, features in configurations.items():
            selected = X[:, [columns[f] for f in features]]
            results[protocol][name] = fold_metrics(selected, y, groups, protocol)
            print(f"{protocol:26} {name:20} AUROC={results[protocol][name]['mean_auroc']:.4f} "
                  f"F1={results[protocol][name]['mean_f1']:.4f}", flush=True)
    for protocol, entries in results.items():
        baseline = entries["All_5_Signals"]["mean_auroc"]
        baseline_f1 = entries["All_5_Signals"]["mean_f1"]
        for name, entry in entries.items():
            entry["auroc_drop_vs_full"] = baseline - entry["mean_auroc"]
            entry["f1_drop_vs_full"] = baseline_f1 - entry["mean_f1"]

    def full_model(protocol):
        if protocol not in results:
            return None
        return results[protocol]["All_5_Signals"]["mean_auroc"]

    grouped, ungrouped = full_model("groupkfold_by_seed"), full_model("stratifiedkfold_ungrouped")
    payload = {
        "analysis": "syndet_lite_signal_ablation_both_cv_protocols",
        "protocols_run": list(protocols),
        "n_documents": int(y.size), "n_synthetic": int(y.sum()),
        "n_features": len(ALL_FEATURES), "n_seed_groups": int(len(set(groups.tolist()))),
        "feature_order": ALL_FEATURES, "signal_groups": SIGNALS, "xgb_params": XGB_PARAMS,
        "grouping_rule": "seed id; a human seed and every rewrite derived from it share one group",
        "zero_substitutions_for_missing_or_nan": data["zero_substitutions"],
        "cache_sha256": data["cache_sha256"],
        "results": results,
        "full_model_protocol_gap": {
            "groupkfold_by_seed": grouped, "stratifiedkfold_ungrouped": ungrouped,
            "difference": None if grouped is None or ungrouped is None else grouped - ungrouped,
            "reading": "Same features, same estimator, same documents; the only difference is whether "
                       "seed-and-rewrite pairs are kept in the same fold. The two protocols agree to "
                       "about 0.0003, so the fold rule does not explain the 0.9810 in the shipped "
                       "ablation_results.json, which is not reproducible from these caches.",
        },
        "runtime_seconds": round(time.time() - started, 1),
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "platform": platform.platform()},
        "limitations": [
            "StandardScaler is fitted on all rows before cross-validation, reproducing the original "
            "scripts. Gradient-boosted trees split on feature order, so this does not move AUROC.",
            "Features come from the shipped caches; this reproduces the CV protocol, not extraction.",
            "GroupKFold folds are unequal in size, so its mean over folds and its pooled out-of-fold "
            "AUROC are different estimates; both are reported.",
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("\nfull model " + ", ".join(f"{name} {value:.4f}" for name, value in
                                      (("grouped", grouped), ("ungrouped", ungrouped)) if value is not None))
    print(f"saved -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
