#!/usr/bin/env python3
"""Detection at recursive generation depths 2 to 5, which no evaluation in this paper covered.

Why this exists. The benchmark advertises five recursive generation depths, but the in-domain file
`webmix_collapse_v5_train.jsonl` holds only generations 0 and 1: the 1,156 documents at depths 2 to 5
are in the master file and in no detector evaluation. The depth appendix therefore reported counts and
average word counts and inferred, from the monotone decline in length, that a length-correlated
detector would look progressively better with depth. This script measures that instead of inferring
it.

Protocol, and its asymmetry stated up front. The positive class at depth d is the depth-d synthetic
documents, scored by a model fit on all 9,462 in-domain rows using the released caches, with the
depth-d features extracted by `syndet_features.py`, the port that `verify_syndet_features.py` checks
against those caches. That is the same train-on-caches, test-on-port protocol as
`recompute_syndet_ood.py`, and the same reason to read `verified15` rather than `full19`. The negative
class is the human rows, carried at their published out-of-fold scores, so no row on either side is
scored by a model that saw it. The two sides are scored by different fits of the same estimator, which
is the price of the depth documents having no human counterpart of their own; it is disclosed rather
than smoothed over.

The seeds are shared. A depth-5 document is an iterated rewrite of a C4 seed whose human original is
in the training set, so content leakage from the human side is present by construction and is not
something this design can remove. Read the per-depth numbers as a comparison across depths, where that
leakage is constant, rather than as a clean held-out measurement.

Word count alone gets the same treatment, as CAP Step 1, because the question is whether the
ensemble's behaviour across depths is anything more than the length trend.

    python depth_evaluation.py [--refresh]

Needs the feature environment, experiments/featenv.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

import recompute_syndet_ood as rs
import syndet_features as sf

MASTER = rs.WEBMIX / "data/benchmark/webmix_collapse_v5_master.jsonl"
OOF = rs.WEBMIX / "results/verified_indomain/evaluate-cached/oof_predictions.jsonl"
FEATURE_CACHE = rs.RESULTS / "depth_features_ported.jsonl"
OUT = rs.RESULTS / "depth_evaluation.json"

RESAMPLES = 2000
SEED = 42


def extract_depths(refresh=False):
    """Port features for every master-file document at generation 2 or deeper."""
    if FEATURE_CACHE.exists() and not refresh:
        return [json.loads(line) for line in FEATURE_CACHE.open(encoding="utf-8")]

    documents = [json.loads(line) for line in MASTER.open(encoding="utf-8")
                 if json.loads(line).get("generation", 0) >= 2]
    print(f"extracting features for {len(documents)} documents at depth 2 or deeper")
    out = []
    for index, doc in enumerate(documents, 1):
        text = doc["text"]
        record = {
            "id": doc["id"],
            "generation": doc["generation"],
            "model": doc.get("model"),
            "is_synthetic": int(doc["is_synthetic"]),
            "word_count": len(text.split()),
            "families_declined": [],
        }
        variants = sf.signal1_variants(text)
        if variants is None:
            record["families_declined"].append("s1")
        else:
            record.update(variants["nats"])
        for family, function in (("s2", sf.signal2), ("s3", sf.signal3),
                                 ("s4", sf.signal4), ("s5", sf.signal5)):
            part = function(text)
            if part is None:
                record["families_declined"].append(family)
            else:
                record.update(part)
        out.append(record)
        if index % 100 == 0:
            print(f"  extracted {index}/{len(documents)}", flush=True)

    with FEATURE_CACHE.open("w", encoding="utf-8") as handle:
        for record in out:
            handle.write(json.dumps(record) + "\n")
    print(f"  wrote {FEATURE_CACHE}")
    return out


def component_bootstrap(components, labels, scores, rng):
    """Percentile interval resampling connected components, the in-domain convention of this paper."""
    order = {}
    for component, label, score in zip(components, labels, scores):
        order.setdefault(component, []).append((label, score))
    keys = list(order)
    values = []
    for _ in range(RESAMPLES):
        picked = rng.choice(len(keys), size=len(keys), replace=True)
        boot_labels, boot_scores = [], []
        for index in picked:
            for label, score in order[keys[index]]:
                boot_labels.append(label)
                boot_scores.append(score)
        if len(set(boot_labels)) < 2:
            continue
        values.append(roc_auc_score(boot_labels, boot_scores))
    if not values:
        return None
    return {"ci_low": float(np.percentile(values, 2.5)),
            "ci_high": float(np.percentile(values, 97.5)),
            "resamples": len(values), "components": len(keys)}


def protocol_control(X, labels, folds, components, oof_scores, rng):
    """Bound the asymmetry: run the same protocol on depth-1 rows, where the answer is known.

    The depth rows are scored by a model fit on everything while the human rows carry out-of-fold
    scores, so the two classes are scored by different fits. This applies that exact arrangement to
    documents whose out-of-fold AUROC is already known. Hold out the components of a tenth of the
    depth-1 synthetic rows, fit on the rest, score the held-out synthetic rows with that fit, and
    compare them against the human rows at their published out-of-fold scores. If the protocol
    inflates, this reads above the 0.985 the honest out-of-fold split gives on the same features.
    """
    synthetic = np.flatnonzero(labels == 1)
    synthetic_components = sorted({components[i] for i in synthetic})
    held = set(rng.choice(synthetic_components,
                          size=max(1, len(synthetic_components) // 10), replace=False).tolist())
    held_mask = np.array([c in held for c in components])
    test = held_mask & (labels == 1)
    if not test.any():
        return None
    model = XGBClassifier(**rs.XGB_PARAMS)
    model.fit(X[~held_mask], labels[~held_mask])
    scores = model.predict_proba(X[test])[:, 1]
    human = labels == 0
    all_labels = np.concatenate([np.zeros(int(human.sum())), np.ones(int(test.sum()))])
    all_scores = np.concatenate([oof_scores[human], scores])
    return {
        "what": ("depth-1 synthetic rows scored by a model fit without their components, against the "
                 "human rows at their out-of-fold scores, which is the depth protocol applied where "
                 "the out-of-fold answer is known"),
        "held_out_components": len(held),
        "held_out_synthetic_rows": int(test.sum()),
        "auroc": float(roc_auc_score(all_labels, all_scores)),
        "same_rows_out_of_fold_auroc": float(roc_auc_score(
            np.concatenate([np.zeros(int(human.sum())), np.ones(int(test.sum()))]),
            np.concatenate([oof_scores[human], oof_scores[test]]))),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    rows, _manifest = rs.load_folds()
    ids = [row["id"] for row in rows]
    labels = np.array([int(row["label"]) for row in rows])
    folds = np.array([int(row["fold"]) for row in rows])
    components = [row["component"] for row in rows]
    cached = rs.load_cache_matrix(ids)

    oof = {}
    for line in OOF.open(encoding="utf-8"):
        record = json.loads(line)
        oof[record["id"]] = record
    words_in = np.array([float(oof[i]["length"]) for i in ids])

    depth_records = extract_depths(refresh=args.refresh)
    by_depth = {}
    for record in depth_records:
        by_depth.setdefault(record["generation"], []).append(record)

    report = {
        "analysis": "detection_at_recursive_generation_depths_2_to_5",
        "why": ("the in-domain file holds only generations 0 and 1, so the 1,156 documents at depths "
                "2 to 5 were in no detector evaluation in this paper"),
        "protocol": ("positives are depth-d synthetic documents scored by a model fit on all in-domain "
                     "rows from the released caches, with depth-d features from syndet_features.py; "
                     "negatives are the human rows at their published out-of-fold scores"),
        "known_asymmetry": ("the two classes are scored by different fits of the same estimator, and "
                            "the depth documents are iterated rewrites of seeds whose human originals "
                            "are in the training set, so seed content is shared by construction"),
        "resamples": RESAMPLES,
        "seed": SEED,
        "resampling_unit": "connected_component",
        "human_rows": int((labels == 0).sum()),
        "human_mean_word_count": float(words_in[labels == 0].mean()),
        "feature_sets": {},
    }

    human_mask = labels == 0
    human_components = [c for c, keep in zip(components, human_mask) if keep]
    rng = np.random.default_rng(SEED)

    # CAP Step 1 on the same rows: log word count alone, fit on all in-domain rows.
    control = LogisticRegression(max_iter=1000)
    control.fit(np.log1p(words_in).reshape(-1, 1), labels)
    control_oof = np.full(labels.size, np.nan)
    for fold in sorted(set(folds.tolist())):
        test = folds == fold
        fold_model = LogisticRegression(max_iter=1000)
        fold_model.fit(np.log1p(words_in[~test]).reshape(-1, 1), labels[~test])
        control_oof[test] = fold_model.predict_proba(
            np.log1p(words_in[test]).reshape(-1, 1))[:, 1]
    report["word_count_only_in_domain_out_of_fold_auroc"] = float(
        roc_auc_score(labels, control_oof))

    for set_name, spec in rs.FEATURE_SETS.items():
        features = spec["features"]
        X = np.column_stack([[cached[name][i] for i in ids] for name in features])
        oof_scores, per_fold = rs.out_of_fold(X, labels, folds)
        published = float(roc_auc_score(labels, oof_scores))
        model = XGBClassifier(**rs.XGB_PARAMS)
        model.fit(X, labels)

        entry = {
            "note": spec["note"],
            "in_domain_out_of_fold_auroc": published,
            "per_fold": per_fold,
            "protocol_control_on_depth_1": protocol_control(
                X, labels, folds, components, oof_scores, np.random.default_rng(SEED)),
            "depths": {},
        }
        for depth in sorted(by_depth):
            records = [r for r in by_depth[depth] if not r["families_declined"]]
            declined = [r["id"] for r in by_depth[depth] if r["families_declined"]]
            if not records:
                continue
            X_depth = np.column_stack([[r[name] for r in records] for name in features])
            depth_scores = model.predict_proba(X_depth)[:, 1]
            depth_words = np.array([float(r["word_count"]) for r in records])

            all_labels = np.concatenate([np.zeros(int(human_mask.sum())),
                                         np.ones(len(records))])
            all_scores = np.concatenate([oof_scores[human_mask], depth_scores])
            all_components = human_components + [f"depth{depth}:{r['id']}" for r in records]
            auroc = float(roc_auc_score(all_labels, all_scores))

            control_scores = control.predict_proba(np.log1p(depth_words).reshape(-1, 1))[:, 1]
            control_all = np.concatenate([control_oof[human_mask], control_scores])
            control_auroc = float(roc_auc_score(all_labels, control_all))

            entry["depths"][str(depth)] = {
                "n_synthetic_scored": len(records),
                "n_synthetic_declined": len(declined),
                "declined_ids": declined[:10],
                "mean_word_count": float(depth_words.mean()),
                "auroc": auroc,
                "interval": component_bootstrap(all_components, all_labels, all_scores, rng),
                "word_count_only_auroc": control_auroc,
                "word_count_only_interval": component_bootstrap(
                    all_components, all_labels, control_all, rng),
                "score_to_word_count_spearman_on_the_depth_rows": float(
                    spearmanr(depth_scores, depth_words).statistic),
            }

        depths = sorted(entry["depths"])
        ensemble = [entry["depths"][d]["auroc"] for d in depths]
        length = [entry["depths"][d]["word_count_only_auroc"] for d in depths]
        words = [entry["depths"][d]["mean_word_count"] for d in depths]
        entry["across_depths"] = {
            "depths": depths,
            "mean_word_count": words,
            "ensemble_auroc": ensemble,
            "word_count_only_auroc": length,
            "mean_word_count_decreasing": all(a > b for a, b in zip(words, words[1:])),
            "ensemble_auroc_increasing": all(a < b for a, b in zip(ensemble, ensemble[1:])),
            "word_count_only_auroc_increasing": all(a < b for a, b in zip(length, length[1:])),
            "ensemble_minus_word_count": [a - b for a, b in zip(ensemble, length)],
        }
        report["feature_sets"][set_name] = entry

    OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    for set_name, entry in report["feature_sets"].items():
        print(f"\n{set_name}: in-domain out-of-fold {entry['in_domain_out_of_fold_auroc']:.4f}")
        control_entry = entry["protocol_control_on_depth_1"]
        if control_entry:
            print(f"  protocol control on depth 1: {control_entry['auroc']:.4f} under the depth "
                  f"protocol against {control_entry['same_rows_out_of_fold_auroc']:.4f} out of fold "
                  f"on the same {control_entry['held_out_synthetic_rows']} rows")
        header = (f"{'depth':>5s} {'n':>5s} {'words':>7s} {'ensemble':>24s} {'word count':>24s} "
                  f"{'rho':>7s}")
        print(header)
        print("-" * len(header))
        for depth in sorted(entry["depths"]):
            cell = entry["depths"][depth]
            interval = cell["interval"]
            control_interval = cell["word_count_only_interval"]
            print(f"{depth:>5s} {cell['n_synthetic_scored']:>5d} {cell['mean_word_count']:>7.1f} "
                  f"{cell['auroc']:.4f} [{interval['ci_low']:.4f},{interval['ci_high']:.4f}] "
                  f"{cell['word_count_only_auroc']:.4f} "
                  f"[{control_interval['ci_low']:.4f},{control_interval['ci_high']:.4f}] "
                  f"{cell['score_to_word_count_spearman_on_the_depth_rows']:>7.3f}")
        print(json.dumps(entry["across_depths"], indent=2))
    print(f"\nword count alone, in domain out of fold: "
          f"{report['word_count_only_in_domain_out_of_fold_auroc']:.4f}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
