#!/usr/bin/env python3
"""The originally generated split, with one feature implementation on both sides.

The paper's inversion result, an AUROC of 0.204 on originally generated text, comes from
historical/source/src/detection/eval_original_gen.py. That file has the same defect as the
out-of-domain evaluation recompute_syndet_ood.py replaced, and one more besides:

  * it trains on the released feature caches and scores documents it featurizes itself, with a fourth
    implementation of the nineteen features. Its signal 1 is in nats, so it matches the cache
    convention there, but signals 2 through 5 do not: burstiness comes from per-sentence presence
    indicators rather than the training-time definition, lexical richness uses a top-20 vocabulary
    mass and a Jaccard overlap the caches never held, and any family that raises is written as zeros
    rather than declining the document.
  * it standardizes the training matrix with StandardScaler and applies that scaler to its own
    features, while the published in-domain path fits the same booster on raw values.

So the reported 0.204 is not a measurement of what happens when the length relationship inverts. It
is a measurement of a model reading a different featurizer through a scaler the published path does
not use. This script supplies the missing measurement: the extractors that wrote the caches, on both
sides, with the estimator and the fold manifest of the published in-domain run.

What it reports, for the verified fifteen features and for all nineteen:

  1. AUROC on the 787 documents of data/original_generation, beside word count alone on the same
     rows, which is the number the inversion claim is really about.
  2. The CAP Step 3 length-matched AUROC, and the rank correlation between score and word count.
  3. A per-category breakdown, and the same figures restricted to the four categories both classes
     contain. The synthetic side has a fifth, howto_guide, with no human counterpart, so the
     unrestricted number mixes the length inversion with a composition difference.
  4. The signal-1 exponentiation diagnostic, for continuity with the out-of-domain recomputation.

Feature extraction is cached in results/original_gen_features_ported.jsonl and reused on a rerun.

    python recompute_original_gen.py [--refresh]

Needs the feature environment, experiments/featenv, not the pinned reproduction environment.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

import bootstrap_cap_table as bs
import recompute_syndet_ood as rso
import syndet_features as sf

ROOT = rso.ROOT
WEBMIX = rso.WEBMIX
SPLIT_FILES = {
    0: WEBMIX / "data/original_generation/original_gen_human.jsonl",
    1: WEBMIX / "data/original_generation/original_gen_synthetic.jsonl",
}
SHIPPED = WEBMIX / "historical/results/original_gen_evaluation.json"

RESULTS = rso.RESULTS
FEATURE_CACHE = RESULTS / "original_gen_features_ported.jsonl"


def load_documents():
    out = []
    for label, path in SPLIT_FILES.items():
        for line in path.open(encoding="utf-8"):
            row = json.loads(line)
            out.append({
                "id": row["id"],
                "label": label,
                "category": row["category"],
                "model": row.get("model", "human"),
                "text": row["text"],
                "recorded_word_count": int(row["word_count"]),
            })
    return out


def extract(refresh=False):
    """Nineteen features plus the exponentiated signal-1 variant for every document in the split."""
    if FEATURE_CACHE.exists() and not refresh:
        return [json.loads(line) for line in FEATURE_CACHE.open(encoding="utf-8")]

    documents = load_documents()
    out = []
    for index, doc in enumerate(documents, 1):
        text = doc["text"]
        record = {
            "id": doc["id"],
            "label": doc["label"],
            "category": doc["category"],
            "model": doc["model"],
            "word_count": len(text.split()),
            "recorded_word_count": doc["recorded_word_count"],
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
        if index % 100 == 0:
            print(f"  extracted {index}/{len(documents)}", flush=True)

    with FEATURE_CACHE.open("w", encoding="utf-8") as handle:
        for record in out:
            handle.write(json.dumps(record) + "\n")
    print(f"  wrote {FEATURE_CACHE}")
    return out


def interval(labels, scores):
    draws = bs.stratified_draws(labels, np.random.default_rng(bs.SEED), bs.RESAMPLES)
    bounds = bs.interval(labels, scores, draws)
    return {"ci_low": bounds["ci_low"], "ci_high": bounds["ci_high"],
            "resamples_used": bounds["resamples_used"],
            "resampling_unit": "rows, stratified by class"}


def summarize(ids, labels, scores, lengths, categories):
    """Everything reported about one score vector on one row set."""
    cell = rso.describe(np.asarray(ids), labels, scores, lengths, np.asarray(categories))
    cell["per_category"] = cell.pop("per_domain")
    cell["bootstrap"] = interval(labels, scores)
    cell["word_count_bootstrap"] = interval(labels, -lengths)
    return cell


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true",
                        help="re-extract the features instead of reusing the cache")
    args = parser.parse_args()

    fold_rows, manifest = rso.load_folds()
    ids_in = [row["id"] for row in fold_rows]
    y_in = np.asarray([row["label"] for row in fold_rows], dtype=int)
    lengths_in = np.asarray([row["length"] for row in fold_rows], dtype=float)
    cached = rso.load_cache_matrix(ids_in)
    print(f"in-domain rows from the published manifest: {len(ids_in)}, "
          f"{int((y_in == 0).sum())} human and {int((y_in == 1).sum())} synthetic")

    print("extracting the originally generated split with the ported extractors")
    records = extract(refresh=args.refresh)
    declined = [r for r in records if r["families_declined"]]
    print(f"documents: {len(records)}, at least one family declined for {len(declined)}")

    ids_all = np.asarray([r["id"] for r in records])
    y_all = np.asarray([r["label"] for r in records], dtype=int)
    words_all = np.asarray([r["word_count"] for r in records], dtype=float)
    categories_all = np.asarray([r["category"] for r in records])
    shipped = json.loads(SHIPPED.read_text(encoding="utf-8"))

    human_categories = set(categories_all[y_all == 0])
    synthetic_categories = set(categories_all[y_all == 1])
    shared_categories = human_categories & synthetic_categories

    report = {
        "analysis": "the_originally_generated_split_under_one_feature_implementation",
        "why": ("the reported 0.204 was produced by a fourth implementation of the nineteen features, "
                "read through a StandardScaler the published in-domain path does not use, so it "
                "measured an implementation change rather than the effect of an inverted length "
                "relationship"),
        "split": {
            "files": [str(p.relative_to(ROOT)) for p in SPLIT_FILES.values()],
            "n": len(records),
            "n_human": int((y_all == 0).sum()),
            "n_synthetic": int((y_all == 1).sum()),
            "mean_words_human": float(words_all[y_all == 0].mean()),
            "mean_words_synthetic": float(words_all[y_all == 1].mean()),
            "length_ratio_human_over_synthetic":
                float(words_all[y_all == 0].mean() / words_all[y_all == 1].mean()),
            "direction": ("the human documents are the shorter class here, the reverse of the "
                          "benchmark, which is what makes this split a test of the length shortcut"),
            "categories_human": sorted(human_categories),
            "categories_synthetic": sorted(synthetic_categories),
            "categories_in_both": sorted(shared_categories),
            "composition_caveat": (
                "the synthetic side carries a category the human side does not, so any figure over "
                "all 787 documents mixes the inverted length relationship with a difference in what "
                "the two classes are about; the restricted figures below drop it"),
            "generators": sorted(set(r["model"] for r in records if r["label"] == 1)),
        },
        "shipped_result": {
            "path": str(SHIPPED.relative_to(ROOT)),
            "auroc": shipped["syndet_auroc"],
            "n_human": shipped["n_human"],
            "n_synthetic": shipped["n_synth"],
            "recorded_mean_words_human": shipped["human_avg_words"],
            "recorded_mean_words_synthetic": shipped["synth_avg_words"],
            "note": ("written by eval_original_gen.py, which trains on the caches and scores its own "
                     "extractor's output through a StandardScaler, zero-filling any family that "
                     "raises instead of declining the document, which is why its row count is the "
                     "full split"),
        },
        "fold_manifest": {
            "path": str(rso.FOLDS.relative_to(ROOT)),
            "signature_sha256": manifest["signature_sha256"],
        },
        "xgb_params": rso.XGB_PARAMS,
        "feature_port": "syndet_features.py, checked by verify_syndet_features.py",
        "documents_with_a_declined_family": len(declined),
        "resamples": bs.RESAMPLES,
        "seed": bs.SEED,
        "feature_sets": {},
    }

    for set_name, spec in rso.FEATURE_SETS.items():
        names = spec["features"]
        families = set(spec["families"])
        X_in = np.column_stack([[cached[name][i] for i in ids_in] for name in names])
        model = XGBClassifier(**rso.XGB_PARAMS)
        model.fit(X_in, y_in)

        rows = np.asarray([index for index, record in enumerate(records)
                           if not (families & set(record["families_declined"]))], dtype=int)
        X = np.column_stack([[records[i][name] for i in rows] for name in names])
        scored = model.predict_proba(X)[:, 1]
        y = y_all[rows]
        words = words_all[rows]
        cats = categories_all[rows]

        entry = {
            "features": list(names),
            "n_features": len(names),
            "note": spec["note"],
            "all_rows": summarize(ids_all[rows], y, scored, words, cats),
            "probability_distribution": {
                "median_human": float(np.median(scored[y == 0])),
                "median_synthetic": float(np.median(scored[y == 1])),
                "fraction_above_0.99": float((scored > 0.99).mean()),
            },
        }
        entry["all_rows"]["declined_documents"] = int(len(records) - rows.size)

        keep = np.asarray([i for i, c in enumerate(cats) if c in shared_categories], dtype=int)
        entry["categories_in_both_classes"] = summarize(
            ids_all[rows][keep], y[keep], scored[keep], words[keep], cats[keep]
        )
        entry["categories_in_both_classes"]["what"] = (
            "the same model and scores, restricted to the four categories both classes contain"
        )

        if "s1" in families:
            swapped = np.asarray([
                [records[i]["exponentiated"][name] if name in sf.S1_FEATURES else records[i][name]
                 for name in names]
                for i in rows
            ], dtype=float)
            bad = model.predict_proba(swapped)[:, 1]
            entry["signal1_convention_diagnostic"] = {
                "what": ("the same model and the same rows, with signal 1 exponentiated as "
                         "eval_ood_v2.py computed it and every other feature unchanged"),
                "auroc": float(roc_auc_score(y, bad)),
                "auroc_with_signal1_in_nats": entry["all_rows"]["auroc"],
                "fraction_above_0.99": float((bad > 0.99).mean()),
            }

        entry["per_generator"] = {}
        models_here = np.asarray([records[i]["model"] for i in rows])
        human = scored[y == 0]
        for generator in sorted(set(models_here[y == 1])):
            take = np.flatnonzero((models_here == generator) & (y == 1))
            merged_scores = np.concatenate([human, scored[take]])
            merged_labels = np.concatenate([np.zeros(human.size, int), np.ones(take.size, int)])
            entry["per_generator"][generator] = {
                "n_synthetic": int(take.size),
                "auroc_against_all_human": float(roc_auc_score(merged_labels, merged_scores)),
                "mean_words": float(words[take].mean()),
            }

        out_csv = RESULTS / f"scores/syndet_recomputed_{set_name}_original_gen.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", encoding="utf-8") as handle:
            handle.write("id,category,model,is_synthetic,word_count,prob_synthetic\n")
            for position, index in enumerate(rows):
                handle.write(f"{records[index]['id']},{records[index]['category']},"
                             f"{records[index]['model']},{y_all[index]},"
                             f"{int(words_all[index])},{scored[position]:.10f}\n")
        entry["per_document_scores"] = str(out_csv.relative_to(RESULTS.parent))

        report["feature_sets"][set_name] = entry

    out = RESULTS / "recompute_original_gen.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print()
    split = report["split"]
    print(f"split: {split['n']} documents, human mean {split['mean_words_human']:.0f} words "
          f"against synthetic {split['mean_words_synthetic']:.0f}, "
          f"ratio {split['length_ratio_human_over_synthetic']:.3f}")
    print(f"shipped result, for the record: AUROC {report['shipped_result']['auroc']:.4f} "
          f"on all {split['n']} documents")
    print()
    for set_name, entry in report["feature_sets"].items():
        cell = entry["all_rows"]
        restricted = entry["categories_in_both_classes"]
        print(f"{set_name} ({entry['n_features']} features)")
        print(f"  all rows                n {cell['n']:4d}  AUROC {cell['auroc']:.4f} "
              f"[{cell['bootstrap']['ci_low']:.4f}, {cell['bootstrap']['ci_high']:.4f}]  "
              f"Step 3 {cell['step3_matched'].get('auroc', float('nan')):.4f}  "
              f"Spearman with words {cell['spearman_score_to_word_count']:+.3f}")
        print(f"    word count alone on those rows: "
              f"{cell['step1_word_count_only_auroc_shorter_is_synthetic']:.4f} "
              f"[{cell['word_count_bootstrap']['ci_low']:.4f}, "
              f"{cell['word_count_bootstrap']['ci_high']:.4f}]")
        print(f"  categories in both      n {restricted['n']:4d}  AUROC {restricted['auroc']:.4f} "
              f"[{restricted['bootstrap']['ci_low']:.4f}, "
              f"{restricted['bootstrap']['ci_high']:.4f}]  "
              f"word count alone "
              f"{restricted['step1_word_count_only_auroc_shorter_is_synthetic']:.4f}")
        print("  per category: " + "  ".join(
            f"{name} {c['auroc']:.3f} (n {c['n']})" for name, c in cell["per_category"].items()))
        distribution = entry["probability_distribution"]
        print(f"  probabilities: human median {distribution['median_human']:.4f}, synthetic median "
              f"{distribution['median_synthetic']:.4f}, "
              f"{distribution['fraction_above_0.99']:.1%} above 0.99")
        diagnostic = entry.get("signal1_convention_diagnostic")
        if diagnostic:
            print(f"  same rows with signal 1 exponentiated: AUROC {diagnostic['auroc']:.4f}")
        print()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
