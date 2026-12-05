#!/usr/bin/env python3
import os
import json
import glob
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
)
from xgboost import XGBClassifier
import warnings

warnings.filterwarnings("ignore")

RESULTS_DIR = "experiments/results"
OUT = "runs/contamination_robustness.json"
BOOTSTRAP_SEED = 12345
N_BOOTSTRAP = 1000

SIGNAL_GROUPS = {
    "s1": ["ppl_mean", "ppl_variance", "ppl_skewness", "ppl_kurtosis"],
    "s2": ["lex_ttr", "lex_hapax_ratio", "lex_yules_k", "lex_bigram_entropy"],
    "s3": ["burst_mean_burstiness", "burst_vocab_concentration", "burst_topic_coherence"],
    "s4": ["syn_depth_mean", "syn_depth_var", "syn_dep_dist_mean", "syn_sent_len_var"],
    "s5": ["sim_compression_ratio", "sim_trigram_repetition", "sim_para_sim_mean", "sim_para_sim_max"],
}
ALL_FEATURES = [feat for feats in SIGNAL_GROUPS.values() for feat in feats]


def group_id(doc_id):
    parts = doc_id.split("_")
    if doc_id.startswith("syn_") and len(parts) >= 3:
        return f"{parts[1]}_{parts[2]}"
    if doc_id.startswith("c4_") and len(parts) >= 2:
        return f"{parts[0]}_{parts[1]}"
    return doc_id


def load_signals():
    signals = {}
    for name in ["s1", "s2", "s3", "s4", "s5"]:
        path = glob.glob(os.path.join(RESULTS_DIR, f"signal{name[1]}_*.jsonl"))[0]
        docs = {}
        for line in open(path):
            doc = json.loads(line)
            docs[doc["id"]] = doc
        signals[name] = docs
    return signals


def build_frame(signals):
    common = set(signals["s1"])
    for name in ["s2", "s3", "s4", "s5"]:
        common &= set(signals[name])

    rows = []
    for doc_id in sorted(common):
        row = {
            "id": doc_id,
            "is_synthetic": int(signals["s1"][doc_id]["is_synthetic"]),
            "contamination_level": signals["s1"][doc_id].get("contamination_level", None),
        }
        for name, feats in SIGNAL_GROUPS.items():
            for feat in feats:
                value = signals[name][doc_id].get(feat, 0.0)
                if value is None or (isinstance(value, float) and np.isnan(value)):
                    value = 0.0
                row[feat] = float(value)
        rows.append(row)

    frame = pd.DataFrame(rows)
    frame["group_id"] = frame["id"].apply(group_id)
    return frame


def out_of_fold_predictions(features, labels, groups):
    predictions = np.full(len(labels), np.nan)
    for train_idx, test_idx in GroupKFold(n_splits=5).split(features, labels, groups):
        clf = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
            verbosity=0,
            n_jobs=1,
            tree_method="exact",
        )
        clf.fit(features[train_idx], labels[train_idx])
        predictions[test_idx] = clf.predict_proba(features[test_idx])[:, 1]
    return predictions


def bootstrap_ci(labels, probabilities, threshold):
    rng = np.random.RandomState(BOOTSTRAP_SEED)
    n = len(labels)
    aurocs, precisions = [], []
    for _ in range(N_BOOTSTRAP):
        idx = rng.randint(0, n, n)
        sample_labels, sample_probs = labels[idx], probabilities[idx]
        if len(set(sample_labels)) < 2:
            continue
        aurocs.append(roc_auc_score(sample_labels, sample_probs))
        predictions = (sample_probs >= threshold).astype(int)
        precisions.append(precision_score(sample_labels, predictions, zero_division=0))

    def quantiles(values):
        if not values:
            return [None, None]
        return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]

    return quantiles(aurocs), quantiles(precisions)


def main():
    signals = load_signals()
    frame = build_frame(signals)

    features = StandardScaler().fit_transform(frame[ALL_FEATURES].values)
    labels = frame["is_synthetic"].values
    groups = frame["group_id"].values

    oof = out_of_fold_predictions(features, labels, groups)
    frame["oof_prob"] = oof

    fpr, tpr, thresholds = roc_curve(labels, oof)
    threshold = float(thresholds[np.argmax(tpr - fpr)])

    per_level = []
    for level in sorted(l for l in frame.contamination_level.dropna().unique() if l > 0):
        subset = frame[frame.contamination_level == level]
        level_labels = subset.is_synthetic.values
        level_probs = subset.oof_prob.values
        if len(set(level_labels)) < 2:
            continue
        predictions = (level_probs >= threshold).astype(int)
        auroc_ci, precision_ci = bootstrap_ci(level_labels, level_probs, threshold)
        per_level.append({
            "level": float(level),
            "n": int(len(subset)),
            "synth_frac": float(level_labels.mean()),
            "auroc": float(roc_auc_score(level_labels, level_probs)),
            "auroc_ci95": auroc_ci,
            "precision": float(precision_score(level_labels, predictions, zero_division=0)),
            "precision_ci95": precision_ci,
            "recall": float(recall_score(level_labels, predictions, zero_division=0)),
            "f1": float(f1_score(level_labels, predictions, zero_division=0)),
        })

    aurocs = [r["auroc"] for r in per_level]
    precisions = [r["precision"] for r in per_level]
    summary = {
        "threshold_youden": threshold,
        "pooled_auroc": float(roc_auc_score(labels, oof)),
        "auroc_range": float(max(aurocs) - min(aurocs)),
        "precision_range": float(max(precisions) - min(precisions)),
        "per_level": per_level,
    }

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(summary, open(OUT, "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
