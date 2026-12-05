#!/usr/bin/env python3
"""Measure how much of the in-domain AUROC survives when exact text duplicates are controlled.

The finding this script quantifies. The 9,462-document in-domain set is the intersection of
the five signal caches. Inside it, 679 pairs of rows carry byte-identical text: a human
document published twice under two IDs, once as `c4_NNNNNN` and once as `c4_MMMMMM_human`.
All 679 pairs are human, none mixes labels, and no group is larger than two rows, so 1,358
of 9,462 rows (14.4%) are one of a duplicated pair.

The grouping rule used by the original classifier derives a group from the ID, so
`c4_001309` and `c4_001299_human` land in different groups even though their text is
identical. Under the shipped 5-fold GroupKFold that puts 523 of the 679 pairs on opposite
sides of a fold boundary, meaning 1,046 test rows have an exact text twin in their own
training fold. Grouping by seed ID controls seed-and-rewrite leakage; it does not control
this.

Three protocols are run on the same features so the size of the effect is visible:

    seed                 the shipped rule, group derived from the document ID
    seed_and_text        seed groups and identical-text rows merged into one group, so a
                         duplicate pair can never straddle a fold boundary
    dedup_seed_and_text  one copy of each duplicated text dropped before cross-validation,
                         which is what a corpus release should have shipped

Reading of the result: protocol 2 removes the leakage while keeping every row, protocol 3
removes the rows as well and therefore also changes the evaluation set, so its AUROC is not
measured on the same documents as the other two. Both are reported because they answer
different questions.

    python audit/scripts/duplicate_text_leakage.py \
        --cache-dir historical/experiments/results \
        --out audit/results/ablation/duplicate_text_leakage.json

Limitations:

1. Duplicates are detected on exact bytes. Near-duplicates and paraphrase overlap are not
   measured here and remain unquantified.
2. Features come from the packaged caches, so this reproduces the cross-validation
   protocol, not the feature extraction.
3. StandardScaler is fitted on all rows before cross-validation, reproducing the original
   scripts. Gradient-boosted trees split on feature order, so this does not move AUROC.
"""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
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


def text_index(data_dir):
    """Map every released document ID to its text. Identical IDs must carry identical text."""
    mapping = {}
    for path in sorted(Path(data_dir).rglob("*.jsonl")):
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            identifier, text = row.get("id"), row.get("text")
            if not isinstance(identifier, str) or not isinstance(text, str):
                continue
            if identifier in mapping and mapping[identifier] != text:
                raise SystemExit(f"id {identifier} carries two different texts; refusing to guess")
            mapping[identifier] = text
    return mapping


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
    labels, replaced = [], 0
    for index, identifier in enumerate(identifiers):
        labels.append(int(per_signal["S1_Perplexity"][identifier]["is_synthetic"]))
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
    return {"ids": identifiers, "X": matrix, "y": np.asarray(labels),
            "cache_sha256": digests, "zero_substitutions": replaced}


class Union:
    """Small union-find so a seed group and a text hash can be merged into one fold group."""

    def __init__(self):
        self.parent = {}

    def find(self, key):
        self.parent.setdefault(key, key)
        while self.parent[key] != key:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def join(self, left, right):
        left, right = self.find(left), self.find(right)
        if left != right:
            self.parent[left] = right


def duplicate_pairs(identifiers, texts):
    buckets = {}
    for identifier in identifiers:
        if identifier not in texts:
            raise SystemExit(f"cached id {identifier} has no released text; cannot check duplicates")
        buckets.setdefault(hashlib.sha256(texts[identifier].encode("utf-8")).hexdigest(), []).append(identifier)
    return {digest: members for digest, members in buckets.items() if len(members) > 1}


def evaluate(X, y, groups, label):
    scaler = StandardScaler().fit(X)  # Fitted on all rows, as in the original scripts.
    scaled = scaler.transform(X)
    pooled = np.full(len(y), np.nan)
    per_fold = []
    for train_index, test_index in GroupKFold(n_splits=5).split(scaled, y, groups):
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
    summary["n_documents"] = int(y.size)
    summary["n_groups"] = int(len(set(groups.tolist())))
    summary["folds"] = per_fold
    print(f"{label:22} n={y.size:5d} groups={summary['n_groups']:5d} "
          f"AUROC={summary['mean_auroc']:.4f} pooled={summary['pooled_oof_auroc']:.4f}", flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache-dir", default="historical/experiments/results")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", default="audit/results/ablation/duplicate_text_leakage.json")
    args = parser.parse_args(argv)

    data = load_cache(args.cache_dir)
    identifiers, X, y = data["ids"], data["X"], data["y"]
    texts = text_index(args.data_dir)
    duplicates = duplicate_pairs(identifiers, texts)
    position = {identifier: index for index, identifier in enumerate(identifiers)}

    seed_groups = np.array([seed_group(i) for i in identifiers])
    union = Union()
    for identifier in identifiers:
        union.join(f"seed::{seed_group(identifier)}", f"seed::{seed_group(identifier)}")
    for digest, members in duplicates.items():
        for member in members:
            union.join(f"seed::{seed_group(member)}", f"text::{digest}")
    merged_groups = np.array([union.find(f"seed::{seed_group(i)}") for i in identifiers])

    fold_of = np.zeros(len(identifiers), dtype=int)
    for index, (_, test_index) in enumerate(GroupKFold(n_splits=5).split(X, y, seed_groups)):
        fold_of[test_index] = index
    straddling = [members for members in duplicates.values()
                  if len({fold_of[position[m]] for m in members}) > 1]
    label_of = {identifier: int(y[position[identifier]]) for identifier in identifiers}

    keep = np.ones(len(identifiers), dtype=bool)
    for members in duplicates.values():
        for extra in sorted(members)[1:]:
            keep[position[extra]] = False

    started = time.time()
    results = {
        "seed": evaluate(X, y, seed_groups, "seed"),
        "seed_and_text": evaluate(X, y, merged_groups, "seed_and_text"),
        "dedup_seed_and_text": evaluate(X[keep], y[keep], merged_groups[keep], "dedup_seed_and_text"),
    }

    payload = {
        "analysis": "exact_text_duplicate_leakage_in_the_in_domain_set",
        "n_documents": int(y.size), "n_synthetic": int(y.sum()),
        "duplicate_text_groups": len(duplicates),
        "rows_in_a_duplicate_group": int(sum(len(m) for m in duplicates.values())),
        "duplicate_groups_by_size": {str(size): sum(1 for m in duplicates.values() if len(m) == size)
                                     for size in sorted({len(m) for m in duplicates.values()})},
        "duplicate_groups_mixing_labels": sum(1 for m in duplicates.values()
                                              if len({label_of[i] for i in m}) > 1),
        "duplicate_rows_by_label": {"human": sum(1 for m in duplicates.values() for i in m if label_of[i] == 0),
                                    "synthetic": sum(1 for m in duplicates.values() for i in m if label_of[i] == 1)},
        "duplicate_groups_split_across_folds_under_seed_grouping": len(straddling),
        "test_rows_with_an_exact_twin_in_their_training_fold": int(sum(len(m) for m in straddling)),
        "example_duplicate_pairs": [sorted(m) for m in list(duplicates.values())[:5]],
        "rows_dropped_by_dedup": int((~keep).sum()),
        "protocols": {
            "seed": "5-fold GroupKFold on the group derived from the document id, as shipped.",
            "seed_and_text": "Same rows, but identical-text rows are merged into one group so a "
                             "duplicate pair cannot straddle a fold boundary.",
            "dedup_seed_and_text": "One copy of each duplicated text dropped, then the merged grouping. "
                                   "Evaluated on fewer documents, so not the same evaluation set.",
        },
        "results": results,
        "cache_sha256": data["cache_sha256"],
        "zero_substitutions_for_missing_or_nan": data["zero_substitutions"],
        "runtime_seconds": round(time.time() - started, 1),
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "platform": platform.platform()},
        "limitations": [
            "Duplicates are exact byte matches; near-duplicates and paraphrase overlap are not measured.",
            "Features come from the packaged caches; this reproduces the CV protocol, not extraction.",
            "StandardScaler is fitted on all rows before cross-validation, reproducing the original "
            "scripts. Gradient-boosted trees split on feature order, so this does not move AUROC.",
            "The dedup protocol changes the evaluation set as well as the folds, so its AUROC and the "
            "other two are not measured on the same documents.",
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"saved -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
