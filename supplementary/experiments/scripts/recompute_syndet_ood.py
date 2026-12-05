#!/usr/bin/env python3
"""SynDet-Lite in domain and out of domain, with one feature implementation on both sides.

The problem this script exists to fix. The out-of-domain AUROC the paper reported for SynDet-Lite
came from historical/source/src/detection/eval_ood_v2.py, which recomputes the nineteen features
with a different implementation from the one that produced the in-domain caches the model was
trained on (see the header of syndet_features.py for the full list of differences). Feeding a model
features from a second implementation does not measure domain shift. The package already
says so in webmix/features.py, where the historical full-nineteen path carries the warning that it
is "a within-training historical sensitivity analysis, NOT a valid train/OOD comparison". This
script supplies the comparison that warning withholds.

What it does.

  1. Reads the published fold manifest from results/verified_indomain/evaluate-cached/folds.json, so
     the rows, the components, the labels and the five fold assignments are the ones behind the
     in-domain number already in the paper, not a fresh split.
  2. Builds the in-domain feature matrix from the released caches and reproduces the published
     out-of-fold AUROC as a check that the estimator here is the estimator there.
  3. Extracts the same features for the 1,478 out-of-domain documents with syndet_features.py, the
     port of the cache-writing extractors that verify_syndet_features.py has checked against the
     caches themselves.
  4. Fits one model on all in-domain rows and scores the out-of-domain documents, reporting overall
     AUROC, per-domain AUROC, the CAP Step 3 length-matched AUROC, the rank correlation between
     score and word count, and what happens to a threshold set for 1 percent in-domain false
     positives.

Two feature sets are reported, because they are trustworthy to different degrees.

  * verified15: the fifteen features of signals 1, 2, 3 and 5. The port reproduces the released
     caches for these exactly where the computation is deterministic and to float32 precision where
     it runs a model. This is the set to read.
  * full19: all nineteen, adding signal 4. The four spaCy features do not reproduce the caches on
     this host, and the release pins no spaCy version, so a value here mixes domain shift with a
     parser difference. Reported for continuity with the published table and not to be read as a
     clean transfer measurement.

One diagnostic accompanies them. The same out-of-domain documents are scored a second time with
signal 1 exponentiated, which is what eval_ood_v2.py did, holding every other feature fixed. That
isolates the convention as a cause rather than asserting it.

Feature extraction is cached in results/ood_features_ported.jsonl and reused on a rerun.

    python recompute_syndet_ood.py [--refresh]

Needs the feature environment, experiments/featenv, not the pinned reproduction environment: the
extractors call GPT-2, spaCy and a sentence encoder, none of which the release pins.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, roc_curve
from xgboost import XGBClassifier

import detector_scores as ds
import syndet_features as sf

ROOT = Path(__file__).resolve().parents[2]  # the root of this package
WEBMIX = ROOT
TRAIN = WEBMIX / "data/benchmark/webmix_collapse_v5_train.jsonl"
CACHES = WEBMIX / "historical/experiments/results"
FOLDS = WEBMIX / "results/verified_indomain/evaluate-cached/folds.json"
OOD_BENCH = WEBMIX / "data/ood_v2/ood_large_benchmark.jsonl"
SHIPPED_OOD = WEBMIX / "historical/results/ood_eval_v2/syndet_ood_v2_predictions.csv"

RESULTS = Path(__file__).resolve().parents[1] / "results"
FEATURE_CACHE = RESULTS / "ood_features_ported.jsonl"

# Copied from webmix/models.py so this script and the published in-domain run fit the same estimator.
XGB_PARAMS = {"n_estimators": 200, "max_depth": 6, "learning_rate": 0.1,
              "subsample": 0.8, "colsample_bytree": 0.8, "n_jobs": 2,
              "random_state": 42, "seed": 42, "objective": "binary:logistic",
              "eval_metric": "logloss", "tree_method": "hist", "device": "cpu"}

CACHE_FILES = {
    "s1": ("signal1_perplexity.jsonl", sf.S1_FEATURES),
    "s2": ("signal2_lexical.jsonl", sf.S2_FEATURES),
    "s3": ("signal3_burstiness.jsonl", sf.S3_FEATURES),
    "s4": ("signal4_syntactic.jsonl", sf.S4_FEATURES),
    "s5": ("signal5_similarity.jsonl", sf.S5_FEATURES),
}

FEATURE_SETS = {
    "verified15": {
        "families": ("s1", "s2", "s3", "s5"),
        "features": sf.S1_FEATURES + sf.S2_FEATURES + sf.S3_FEATURES + sf.S5_FEATURES,
        "note": ("signals 1, 2, 3 and 5; the port reproduces the released caches for these, exactly "
                 "where the computation is deterministic and to float32 where it runs a model"),
    },
    "full19": {
        "families": ("s1", "s2", "s3", "s4", "s5"),
        "features": sf.ALL_FEATURES,
        "note": ("all nineteen; the four spaCy features do not reproduce the caches on this host and "
                 "the release pins no spaCy version, so this mixes domain shift with a parser "
                 "difference"),
    },
}
# As recorded in experiments/results/cap_cross_detector.json for "SynDet-Lite 19 features
# (in-domain, out-of-fold)", read from the released oof_predictions.jsonl.
PUBLISHED_INDOMAIN_FULL19 = 0.9868838594895412


def load_folds():
    manifest = json.loads(FOLDS.read_text(encoding="utf-8"))
    rows = sorted(manifest["rows"], key=lambda r: r["id"])
    return rows, manifest


def load_cache_matrix(ids):
    """Cached feature values for the given ids, keyed by feature name."""
    wanted = set(ids)
    values = {}
    for _family, (filename, names) in CACHE_FILES.items():
        for line in (CACHES / filename).open(encoding="utf-8"):
            row = json.loads(line)
            if row["id"] not in wanted:
                continue
            for name in names:
                values.setdefault(name, {})[row["id"]] = float(row[name])
    missing = {name: [i for i in ids if i not in table] for name, table in values.items()}
    if any(missing.values()):
        raise SystemExit("the fold manifest names rows the caches do not cover: "
                         + json.dumps({k: v[:5] for k, v in missing.items() if v}))
    return values


def extract_ood(refresh=False):
    """Nineteen features plus the exponentiated signal-1 variant for every out-of-domain document."""
    if FEATURE_CACHE.exists() and not refresh:
        return [json.loads(line) for line in FEATURE_CACHE.open(encoding="utf-8")]

    documents = [json.loads(line) for line in OOD_BENCH.open(encoding="utf-8")]
    out = []
    for index, doc in enumerate(documents, 1):
        text = doc["text"]
        record = {
            "id": doc["id"],
            "domain": doc["domain"],
            "source_model": doc["source_model"],
            "is_synthetic": int(doc["is_synthetic"]),
            "word_count": len(text.split()),
            "families_declined": [],
        }
        variants = sf.signal1_variants(text)
        if variants is None:
            record["families_declined"].append("s1")
        else:
            record.update(variants["nats"])
            record["exponentiated"] = variants["exponentiated"]
        for family, function in (("s2", sf.signal2), ("s3", sf.signal3),
                                 ("s4", sf.signal4), ("s5", sf.signal5)):
            part = function(text)
            if part is None:
                record["families_declined"].append(family)
            else:
                record.update(part)
        out.append(record)
        if index % 200 == 0:
            print(f"  extracted {index}/{len(documents)}", flush=True)

    with FEATURE_CACHE.open("w", encoding="utf-8") as handle:
        for record in out:
            handle.write(json.dumps(record) + "\n")
    print(f"  wrote {FEATURE_CACHE}")
    return out


def write_run(set_name, records, rows, labels, words, domains, scores, auroc):
    """The same scores in the runner format, so cap_cross_detector.py can read them like any other run.

    Every other detector in the cross-detector table arrives as a raw/<run>.json summary beside a
    raw/<run>.jsonl of per-document scores, staged by stage_scores.py. Writing this recomputation the
    same way means it enters the CAP table, the bootstrap and the Step 4 sweep through the same path,
    with the same AUROC check on the way in, rather than as a special case.
    """
    stem = RESULTS / "raw" / f"syndet_ported_{set_name}_ood"
    stem.parent.mkdir(parents=True, exist_ok=True)
    with stem.with_suffix(".jsonl").open("w", encoding="utf-8") as handle:
        for position, index in enumerate(rows):
            handle.write(json.dumps({
                "id": records[index]["id"],
                "score": float(scores[position]),
                "label": int(labels[index]),
                "domain": domains[index],
                "word_count": int(words[index]),
                "orientation": "higher_is_synthetic",
            }) + "\n")
    stem.with_suffix(".json").write_text(json.dumps({
        "auroc": auroc,
        "method": ("SynDet-Lite feature ensemble, features extracted by syndet_features.py, the port of "
                   "the extractors that wrote the released in-domain caches"),
        "feature_set": set_name,
        "n_features": len(FEATURE_SETS[set_name]["features"]),
        "n_scored": int(rows.size),
        "n_synthetic": int(labels[rows].sum()),
        "trained_on": "all 9,462 in-domain rows of the published fold manifest, raw feature values",
        "estimator": XGB_PARAMS,
        "bench": str(OOD_BENCH.relative_to(ROOT)),
        "per_document_file": stem.with_suffix(".jsonl").name,
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def out_of_fold(X, y, folds):
    """Fold-local fits, out-of-fold probabilities, exactly as webmix/evaluation.py does it."""
    scores = np.full(y.size, np.nan)
    per_fold = []
    for fold in sorted(set(folds)):
        test = folds == fold
        model = XGBClassifier(**XGB_PARAMS)
        model.fit(X[~test], y[~test])
        scores[test] = model.predict_proba(X[test])[:, 1]
        per_fold.append(float(roc_auc_score(y[test], scores[test])))
    if not np.isfinite(scores).all():
        raise SystemExit("some row was never in a test fold")
    return scores, per_fold


def tpr_at_fpr(labels, scores, target):
    fpr, tpr, thresholds = roc_curve(labels, scores)
    allowed = fpr <= target + 1e-12
    if not allowed.any():
        return None
    index = int(np.flatnonzero(allowed)[-1])
    return {"tpr": float(tpr[index]), "fpr": float(fpr[index]),
            "threshold": float(thresholds[index])}


def load_shipped(_cache={}):
    """The predictions eval_ood_v2.py wrote, id to probability."""
    if not _cache:
        with SHIPPED_OOD.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                _cache[row["id"]] = float(row["prob_synthetic"])
    return _cache


def match_once(ids, labels, lengths, _cache={}):
    """CAP Step 3 matching depends only on ids, labels and lengths, so it is computed once per row set."""
    key = hash((tuple(ids), tuple(labels.tolist()), tuple(lengths.tolist())))
    if key not in _cache:
        _cache[key] = np.asarray(
            ds.caliper_match(list(ids), list(labels.astype(int)), list(lengths.astype(float))),
            dtype=int,
        )
    return _cache[key]


def describe(ids, labels, scores, lengths, domains):
    """Everything the paper reports about one score vector on one row set."""
    matched = match_once(ids, labels, lengths)
    result = {
        "n": int(labels.size),
        "n_human": int((labels == 0).sum()),
        "n_synthetic": int((labels == 1).sum()),
        "auroc": float(roc_auc_score(labels, scores)),
        "step1_word_count_only_auroc_shorter_is_synthetic": float(roc_auc_score(labels, -lengths)),
        "mean_words_human": float(lengths[labels == 0].mean()),
        "mean_words_synthetic": float(lengths[labels == 1].mean()),
        "spearman_score_to_word_count": float(spearmanr(scores, lengths).statistic),
        "step3_matched": {"n": int(matched.size)},
        "per_domain": {},
    }
    if matched.size and labels[matched].min() != labels[matched].max():
        result["step3_matched"]["auroc"] = float(
            roc_auc_score(labels[matched], scores[matched])
        )
    for domain in sorted(set(domains)):
        rows = np.flatnonzero(domains == domain)
        y = labels[rows]
        if y.min() == y.max():
            continue
        result["per_domain"][domain] = {
            "n": int(rows.size),
            "n_human": int((y == 0).sum()),
            "n_synthetic": int((y == 1).sum()),
            "auroc": float(roc_auc_score(y, scores[rows])),
            "step1_word_count_only_auroc_shorter_is_synthetic":
                float(roc_auc_score(y, -lengths[rows])),
            "mean_words_human": float(lengths[rows][y == 0].mean()),
            "mean_words_synthetic": float(lengths[rows][y == 1].mean()),
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true",
                        help="re-extract the out-of-domain features instead of reusing the cache")
    args = parser.parse_args()

    fold_rows, manifest = load_folds()
    ids = [row["id"] for row in fold_rows]
    y_in = np.asarray([row["label"] for row in fold_rows], dtype=int)
    folds = np.asarray([row["fold"] for row in fold_rows], dtype=int)
    lengths_in = np.asarray([row["length"] for row in fold_rows], dtype=float)
    cached = load_cache_matrix(ids)
    print(f"in-domain rows from the published manifest: {len(ids)}, "
          f"{int((y_in == 0).sum())} human and {int((y_in == 1).sum())} synthetic")

    print("extracting out-of-domain features with the ported extractors")
    ood = extract_ood(refresh=args.refresh)
    declined = [r for r in ood if r["families_declined"]]
    print(f"out-of-domain documents: {len(ood)}, at least one family declined for {len(declined)}")

    report = {
        "analysis": "syndet_lite_in_domain_and_out_of_domain_under_one_feature_implementation",
        "why": (
            "the shipped out-of-domain number was produced by a second implementation of the same "
            "nineteen features, so it measured an implementation change and not a domain shift"
        ),
        "fold_manifest": {
            "path": str(FOLDS.relative_to(ROOT)),
            "algorithm": manifest["algorithm"],
            "n_splits": manifest["n_splits"],
            "seed": manifest["seed"],
            "signature_sha256": manifest["signature_sha256"],
        },
        "xgb_params": XGB_PARAMS,
        "feature_port": "syndet_features.py, checked by verify_syndet_features.py",
        "ood_documents": len(ood),
        "ood_documents_with_a_declined_family": len(declined),
        "feature_sets": {},
    }

    domains = np.asarray([r["domain"] for r in ood])
    y_ood_all = np.asarray([r["is_synthetic"] for r in ood], dtype=int)
    words_ood_all = np.asarray([r["word_count"] for r in ood], dtype=float)
    ood_ids_all = np.asarray([r["id"] for r in ood])

    for set_name, spec in FEATURE_SETS.items():
        names = spec["features"]
        families = set(spec["families"])
        X_in = np.column_stack([[cached[name][i] for i in ids] for name in names])

        oof, per_fold = out_of_fold(X_in, y_in, folds)
        entry = {
            "features": list(names),
            "n_features": len(names),
            "note": spec["note"],
            "in_domain": describe(
                np.asarray(ids), y_in, oof, lengths_in,
                np.full(len(ids), "c4_rewrites"),
            ),
            "in_domain_mean_fold_auroc": float(np.mean(per_fold)),
            "in_domain_per_fold_auroc": per_fold,
        }
        if set_name == "full19":
            entry["in_domain_matches_published"] = bool(
                abs(entry["in_domain"]["auroc"] - PUBLISHED_INDOMAIN_FULL19) < 1e-9
            )
            entry["published_in_domain_auroc"] = PUBLISHED_INDOMAIN_FULL19

        final = XGBClassifier(**XGB_PARAMS)
        final.fit(X_in, y_in)
        entry["feature_importance"] = {
            name: float(value) for name, value in
            sorted(zip(names, final.feature_importances_), key=lambda t: -t[1])
        }

        usable = [
            index for index, record in enumerate(ood)
            if not (families & set(record["families_declined"]))
        ]
        rows = np.asarray(usable, dtype=int)
        X_ood = np.column_stack([[ood[i][name] for i in rows] for name in names])
        scored = final.predict_proba(X_ood)[:, 1]
        entry["out_of_domain"] = describe(
            ood_ids_all[rows], y_ood_all[rows], scored, words_ood_all[rows], domains[rows]
        )
        entry["out_of_domain"]["probability_distribution"] = {
            "median_human": float(np.median(scored[y_ood_all[rows] == 0])),
            "median_synthetic": float(np.median(scored[y_ood_all[rows] == 1])),
            "fraction_above_0.99": float((scored > 0.99).mean()),
        }
        entry["collapse"] = (
            entry["in_domain"]["auroc"] - entry["out_of_domain"]["auroc"]
        )

        chosen = tpr_at_fpr(y_in, oof, 0.01)
        flagged = scored >= chosen["threshold"]
        entry["threshold_transfer_at_1_percent_in_domain_fpr"] = {
            "threshold": chosen["threshold"],
            "in_domain_fpr": chosen["fpr"],
            "in_domain_tpr": chosen["tpr"],
            "out_of_domain_fpr": float(flagged[y_ood_all[rows] == 0].mean()),
            "out_of_domain_tpr": float(flagged[y_ood_all[rows] == 1].mean()),
        }

        # ---- the diagnostic: the same rows, signal 1 exponentiated ----------------------------
        if "s1" in families:
            swapped = []
            for i in rows:
                record = ood[i]
                swapped.append([
                    record["exponentiated"][name] if name in sf.S1_FEATURES else record[name]
                    for name in names
                ])
            bad = final.predict_proba(np.asarray(swapped, dtype=float))[:, 1]
            entry["signal1_convention_diagnostic"] = {
                "what": ("the same model and the same rows, with signal 1 exponentiated as "
                         "eval_ood_v2.py computed it and every other feature unchanged"),
                "auroc": float(roc_auc_score(y_ood_all[rows], bad)),
                "auroc_with_signal1_in_nats": entry["out_of_domain"]["auroc"],
                "median_human": float(np.median(bad[y_ood_all[rows] == 0])),
                "median_synthetic": float(np.median(bad[y_ood_all[rows] == 1])),
                "fraction_above_0.99": float((bad > 0.99).mean()),
            }

        # ---- the row set is not the shipped row set, so compare on the overlap ------------------
        # The port declines a document whenever any requested family declines, and the training-time
        # signal 3 declines any document with fewer than three topic words, which short documents
        # often are. The shipped extractor kept 1,428 of 1,478. Reading a ported AUROC against the
        # shipped one across two different row sets would confound the implementation with the rows,
        # so both are also reported on the documents they share.
        shipped = load_shipped()
        overlap = [position for position, index in enumerate(rows)
                   if ood_ids_all[index] in shipped]
        if overlap:
            take = np.asarray(overlap, dtype=int)
            source = rows[take]
            shared_ids = ood_ids_all[source]
            y_shared = y_ood_all[source]
            shipped_scores = np.asarray([shipped[i] for i in shared_ids], dtype=float)
            entry["like_for_like_against_the_shipped_predictions"] = {
                "what": ("both score vectors on the documents the two row sets share, so the only "
                         "thing that differs is which implementation computed the features"),
                "n": int(shared_ids.size),
                "n_human": int((y_shared == 0).sum()),
                "n_synthetic": int((y_shared == 1).sum()),
                "ported_features_auroc": float(roc_auc_score(y_shared, scored[take])),
                "shipped_features_auroc": float(roc_auc_score(y_shared, shipped_scores)),
                "shipped_row_set_n": len(shipped),
                "ported_row_set_n": int(rows.size),
                "documents_the_port_declined_that_the_shipped_run_scored":
                    int(len(shipped) - shared_ids.size),
                "step1_word_count_only_auroc_shorter_is_synthetic_on_shared_rows":
                    float(roc_auc_score(y_shared, -words_ood_all[source])),
            }

        report["feature_sets"][set_name] = entry

        # ---- per-document scores, so later analyses do not have to refit ----------------------
        out_csv = RESULTS / f"scores/syndet_recomputed_{set_name}_ood.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", encoding="utf-8") as handle:
            handle.write("id,domain,is_synthetic,word_count,prob_synthetic\n")
            for position, index in enumerate(rows):
                handle.write(f"{ood[index]['id']},{ood[index]['domain']},"
                             f"{y_ood_all[index]},{int(words_ood_all[index])},"
                             f"{scored[position]:.10f}\n")
        entry["per_document_scores"] = str(out_csv.relative_to(RESULTS.parent))
        write_run(set_name, ood, rows, y_ood_all, words_ood_all, domains, scored,
                  entry["out_of_domain"]["auroc"])

    # ---- one signal family at a time, both sides ported ---------------------------------------
    # The paper's per-signal appendix reports which feature families lose the most out of domain.
    # Those numbers came from a mismatched extractor as well, so they are recomputed here with the
    # same implementation on both sides. Each family is fitted on its own features alone, fold-local
    # in domain and once on all rows for the out-of-domain score, and the row set is the documents
    # where that one family scored, which is why the counts differ across families.
    report["per_family"] = {}
    for family, names in (("s1", sf.S1_FEATURES), ("s2", sf.S2_FEATURES), ("s3", sf.S3_FEATURES),
                          ("s4", sf.S4_FEATURES), ("s5", sf.S5_FEATURES)):
        X_in = np.column_stack([[cached[name][i] for i in ids] for name in names])
        oof, _per_fold = out_of_fold(X_in, y_in, folds)
        model = XGBClassifier(**XGB_PARAMS)
        model.fit(X_in, y_in)
        rows = np.asarray([index for index, record in enumerate(ood)
                           if family not in record["families_declined"]], dtype=int)
        X_ood = np.column_stack([[ood[i][name] for i in rows] for name in names])
        scored = model.predict_proba(X_ood)[:, 1]
        y_rows = y_ood_all[rows]
        words_rows = words_ood_all[rows]
        report["per_family"][family] = {
            "features": list(names),
            "in_domain": {
                "n": len(ids),
                "auroc": float(roc_auc_score(y_in, oof)),
                "spearman_score_to_word_count": float(spearmanr(oof, lengths_in).statistic),
            },
            "out_of_domain": {
                "n": int(rows.size),
                "auroc": float(roc_auc_score(y_rows, scored)),
                "spearman_score_to_word_count": float(spearmanr(scored, words_rows).statistic),
                "step1_word_count_only_auroc_shorter_is_synthetic":
                    float(roc_auc_score(y_rows, -words_rows)),
            },
            "drop": float(roc_auc_score(y_in, oof)) - float(roc_auc_score(y_rows, scored)),
            "feature_to_word_count_spearman_in_domain": {
                name: float(spearmanr([cached[name][i] for i in ids], lengths_in).statistic)
                for name in names
            },
        }

    # ---- what the shipped predictions look like, for the record -------------------------------
    shipped_probs, shipped_labels = [], []
    with SHIPPED_OOD.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            shipped_probs.append(float(row["prob_synthetic"]))
            shipped_labels.append(int(row["is_synthetic"]))
    shipped_probs = np.asarray(shipped_probs)
    shipped_labels = np.asarray(shipped_labels)
    report["shipped_predictions"] = {
        "path": str(SHIPPED_OOD.relative_to(ROOT)),
        "n": int(shipped_labels.size),
        "auroc": float(roc_auc_score(shipped_labels, shipped_probs)),
        "median_human": float(np.median(shipped_probs[shipped_labels == 0])),
        "median_synthetic": float(np.median(shipped_probs[shipped_labels == 1])),
        "fraction_above_0.99": float((shipped_probs > 0.99).mean()),
        "note": ("written by eval_ood_v2.py from a model that is not in the release, on features "
                 "from a second implementation; kept here only to document what was reported"),
    }

    out = RESULTS / "recompute_syndet_ood.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print()
    for set_name, entry in report["feature_sets"].items():
        indom = entry["in_domain"]
        ood_entry = entry["out_of_domain"]
        print(f"{set_name} ({entry['n_features']} features)")
        print(f"  in domain, out of fold   n {indom['n']:5d}  AUROC {indom['auroc']:.4f}  "
              f"Step 3 {indom['step3_matched'].get('auroc', float('nan')):.4f}  "
              f"Spearman with words {indom['spearman_score_to_word_count']:+.3f}")
        print(f"  out of domain            n {ood_entry['n']:5d}  AUROC {ood_entry['auroc']:.4f}  "
              f"Step 3 {ood_entry['step3_matched'].get('auroc', float('nan')):.4f}  "
              f"Spearman with words {ood_entry['spearman_score_to_word_count']:+.3f}")
        print("  per domain: " + "  ".join(
            f"{name} {cell['auroc']:.3f} (n {cell['n']})"
            for name, cell in ood_entry["per_domain"].items()))
        print(f"  word count alone on those rows: "
              f"{ood_entry['step1_word_count_only_auroc_shorter_is_synthetic']:.4f}, "
              f"human mean {ood_entry['mean_words_human']:.0f} words against synthetic "
              f"{ood_entry['mean_words_synthetic']:.0f}")
        shared = entry.get("like_for_like_against_the_shipped_predictions")
        if shared:
            print(f"  on the {shared['n']} documents this row set shares with the shipped run: "
                  f"ported features {shared['ported_features_auroc']:.4f}, "
                  f"shipped features {shared['shipped_features_auroc']:.4f}")
        transfer = entry["threshold_transfer_at_1_percent_in_domain_fpr"]
        print(f"  a threshold set for 1% in-domain false positives gives "
              f"{transfer['out_of_domain_fpr']:.3f} out of domain, "
              f"catching {transfer['out_of_domain_tpr']:.3f}")
        diagnostic = entry.get("signal1_convention_diagnostic")
        if diagnostic:
            print(f"  same rows with signal 1 exponentiated: AUROC {diagnostic['auroc']:.4f}, "
                  f"{diagnostic['fraction_above_0.99']:.1%} of probabilities above 0.99")
        if "in_domain_matches_published" in entry:
            print(f"  reproduces the published in-domain AUROC "
                  f"{entry['published_in_domain_auroc']:.6f}: "
                  f"{entry['in_domain_matches_published']}")
        print()

    print("one signal family at a time, both sides ported")
    print(f"  {'family':8s} {'in domain':>10s} {'out':>8s} {'n out':>6s} {'drop':>7s} "
          f"{'rho with words, in domain':>26s}")
    for family, cell in report["per_family"].items():
        print(f"  {family:8s} {cell['in_domain']['auroc']:10.4f} "
              f"{cell['out_of_domain']['auroc']:8.4f} {cell['out_of_domain']['n']:6d} "
              f"{cell['drop']:+7.4f} "
              f"{cell['in_domain']['spearman_score_to_word_count']:+26.3f}")
    print()

    shipped = report["shipped_predictions"]
    print(f"shipped predictions, for the record: n {shipped['n']}, AUROC {shipped['auroc']:.4f}, "
          f"{shipped['fraction_above_0.99']:.1%} above 0.99, "
          f"human median {shipped['median_human']:.4f} against synthetic "
          f"{shipped['median_synthetic']:.4f}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
