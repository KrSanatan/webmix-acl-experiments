#!/usr/bin/env python3
"""Every out-of-domain detector on one shared row set.

The out-of-domain table in the paper compares detectors that were scored on different rows. RoBERTa
and the Binoculars and Fast-DetectGPT rungs cover all 1,478 documents. The judge and the two
DetectGPT rungs cover a 500-document class-balanced subsample. SynDet-Lite covers fewer still,
because the feature extractors decline a document whenever any of the five families declines, and
the training-time signal 3 declines any document with fewer than three topic words, which short
documents often are: with the ported extractors of syndet_features.py the nineteen-feature set is
scored on 1,074 documents, and those 1,074 are longer on average than the 1,478.

A reader comparing 0.855 on 1,074 documents with 0.947 on 1,478 is therefore reading a difference of
method and a difference of rows at the same time. This script removes the second one. It takes the
row set SynDet-Lite actually covers as the reference, restricts every other detector to it, and
reports each detector twice: on its own rows, and on the shared rows.

The 500-document runs cannot cover the reference set, so their intersection is smaller again and is
labelled as such; their two numbers are still comparable with each other and with the same
restriction applied to the detectors that do cover it.

    python ood_common_rows.py
"""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import bootstrap_cap_table as bs
import detector_scores as ds

RESULTS = Path(__file__).resolve().parents[1] / "results"
RESAMPLES = bs.RESAMPLES
SEED = bs.SEED
PORTED = {
    "full19": RESULTS / "scores/syndet_recomputed_full19_ood.csv",
    "verified15": RESULTS / "scores/syndet_recomputed_verified15_ood.csv",
}
REFERENCE = "full19"


def read_ported(path):
    ids, labels, scores, lengths, domains = [], [], [], [], []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            ids.append(row["id"])
            labels.append(int(row["is_synthetic"]))
            scores.append(float(row["prob_synthetic"]))
            lengths.append(float(row["word_count"]))
            domains.append(row["domain"])
    return ids, np.asarray(labels), np.asarray(scores), np.asarray(lengths), domains


def summarize(name, source, ids, labels, scores, lengths, reference):
    """One detector on its own rows and on the rows it shares with the reference set."""
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    lengths = np.asarray(lengths, dtype=float)
    keep = np.asarray([index for index, i in enumerate(ids) if i in reference], dtype=int)
    entry = {
        "detector": name,
        "source": source,
        "own_rows": {
            "n": int(labels.size),
            "auroc": float(roc_auc_score(labels, scores)),
        },
    }
    if keep.size == 0 or labels[keep].min() == labels[keep].max():
        entry["shared_rows"] = {"n": int(keep.size), "auroc": None,
                                "note": "no usable overlap with the reference row set"}
        return entry
    y = labels[keep]
    s = scores[keep]
    w = lengths[keep]
    matched = np.asarray(
        ds.caliper_match([ids[i] for i in keep], y.tolist(), w.tolist()), dtype=int
    )
    draws = bs.stratified_draws(y, np.random.default_rng(SEED), RESAMPLES)
    bounds = bs.interval(y, s, draws)
    shared = {
        "n": int(keep.size),
        "n_human": int((y == 0).sum()),
        "n_synthetic": int((y == 1).sum()),
        "auroc": float(roc_auc_score(y, s)),
        "ci_low": bounds["ci_low"],
        "ci_high": bounds["ci_high"],
        "resamples_used": bounds["resamples_used"],
        "spearman_score_to_word_count": float(spearmanr(s, w).statistic),
        "covers_the_whole_reference_set": bool(keep.size == len(reference)),
        "step3_matched": {"n": int(matched.size)},
    }
    if matched.size and y[matched].min() != y[matched].max():
        shared["step3_matched"]["auroc"] = float(roc_auc_score(y[matched], s[matched]))
    entry["shared_rows"] = shared
    entry["moved_by_the_restriction"] = shared["auroc"] - entry["own_rows"]["auroc"]
    return entry


PAIRS = [
    ("SynDet-Lite, 19 features, ported extractors", "SynDet-Lite, 19 features (OOD)",
     "the same nineteen features under the training-time implementation against the shipped one"),
    ("SynDet-Lite, 19 features, ported extractors", "Word count alone (shorter is synthetic)",
     "the nineteen-feature ensemble against word count alone, out of domain"),
    ("SynDet-Lite, 19 features, ported extractors", "RoBERTa-base, fine-tuned (OOD)",
     "the feature ensemble against the fine-tuned transformer"),
    ("SynDet-Lite, 19 features, ported extractors", "Binoculars, Falcon-7B pair",
     "the feature ensemble against the strongest zero-shot rung"),
    ("SynDet-Lite, 19 features, ported extractors", "SynDet-Lite, 15 features, ported extractors",
     "with and without the four spaCy features the port cannot reproduce"),
]


def paired_difference(first, second, claim, vectors, labels_by_id):
    """A paired bootstrap of the AUROC difference on the documents both detectors scored."""
    left, right = vectors.get(first), vectors.get(second)
    if not left or not right:
        return None
    shared = sorted(set(left) & set(right))
    y = np.asarray([labels_by_id[i] for i in shared], dtype=int)
    if y.size == 0 or y.min() == y.max():
        return None
    a = np.asarray([left[i] for i in shared], dtype=float)
    b = np.asarray([right[i] for i in shared], dtype=float)
    draws = bs.stratified_draws(y, np.random.default_rng(SEED), RESAMPLES)
    values = []
    for row in draws:
        drawn = y[row]
        if drawn.min() == drawn.max():
            continue
        values.append(roc_auc_score(drawn, a[row]) - roc_auc_score(drawn, b[row]))
    values = np.asarray(values)
    low, high = float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))
    return {
        "claim": claim,
        "n": int(y.size),
        "difference": float(roc_auc_score(y, a) - roc_auc_score(y, b)),
        "ci_low": low,
        "ci_high": high,
        "interval_contains_zero": bool(low <= 0.0 <= high),
        "resamples_used": int(values.size),
        "resampling_unit": "rows, stratified by class, the same resample scoring both detectors",
    }


def main():
    ported = {name: read_ported(path) for name, path in PORTED.items() if path.exists()}
    if REFERENCE not in ported:
        raise SystemExit(f"{PORTED[REFERENCE]} is missing; run recompute_syndet_ood.py first")
    reference_ids = set(ported[REFERENCE][0])

    rows = []
    vectors = {}
    labels_by_id = {}

    def register(name, ids, labels, scores):
        vectors[name] = {i: float(s) for i, s in zip(ids, scores)}
        for i, label in zip(ids, labels):
            labels_by_id[i] = int(label)

    for name, (ids, labels, scores, lengths, _domains) in ported.items():
        pretty = f"SynDet-Lite, {'19' if name == 'full19' else '15'} features, ported extractors"
        rows.append(summarize(pretty, str(PORTED[name].relative_to(RESULTS.parent)),
                              ids, labels, scores, lengths, reference_ids))
        register(pretty, ids, labels, scores)

    for detector in ds.load_all():
        if not detector.setting.startswith("ood_"):
            continue
        # The two recomputed rows are read above from their own per-document files, so skipping them
        # here keeps one row per detector rather than two identical ones under different labels.
        if "ported extractors" in detector.name:
            continue
        rows.append(summarize(
            detector.short, detector.source,
            detector.ids.tolist(), detector.labels, detector.scores, detector.lengths,
            reference_ids,
        ))
        register(detector.short, detector.ids.tolist(), detector.labels, detector.scores)

    # Word count alone on the reference rows, as the floor any of these has to clear.
    ids, labels, _scores, lengths, _domains = ported[REFERENCE]
    rows.append(summarize(
        "Word count alone (shorter is synthetic)", "computed from the benchmark file",
        ids, labels, -lengths, lengths, reference_ids,
    ))
    register("Word count alone (shorter is synthetic)", ids, labels, -lengths)

    usable = [r for r in rows if r["shared_rows"].get("auroc") is not None]
    usable.sort(key=lambda r: -r["shared_rows"]["auroc"])
    report = {
        "analysis": "every_out_of_domain_detector_on_the_row_set_syndet_lite_actually_covers",
        "reference_row_set": {
            "source": str(PORTED[REFERENCE].relative_to(RESULTS.parent)),
            "n": len(reference_ids),
            "why": ("the documents where all five ported feature families scored, which is the row "
                    "set the nineteen-feature recomputation is measured on"),
        },
        "detectors": usable + [r for r in rows if r["shared_rows"].get("auroc") is None],
        "resamples": RESAMPLES,
        "seed": SEED,
        "paired_differences": {},
    }
    for first, second, claim in PAIRS:
        result = paired_difference(first, second, claim, vectors, labels_by_id)
        if result is not None:
            report["paired_differences"][f"{first} minus {second}"] = result
    out = RESULTS / "ood_common_rows.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    header = (f"{'detector':44s} {'own n':>6s} {'own':>7s} {'shared n':>9s} {'shared':>7s} "
              f"{'step 3':>7s} {'all':>4s}")
    print(header)
    print("-" * len(header))
    for row in report["detectors"]:
        shared = row["shared_rows"]
        if shared.get("auroc") is None:
            print(f"{row['detector']:44s} {row['own_rows']['n']:6d} "
                  f"{row['own_rows']['auroc']:7.4f} {shared['n']:9d} {'--':>7s} {'--':>7s} {'no':>4s}")
            continue
        step3 = shared["step3_matched"].get("auroc")
        print(f"{row['detector']:44s} {row['own_rows']['n']:6d} {row['own_rows']['auroc']:7.4f} "
              f"{shared['n']:9d} {shared['auroc']:7.4f} "
              f"{(f'{step3:.4f}' if step3 is not None else '--'):>7s} "
              f"{('yes' if shared['covers_the_whole_reference_set'] else 'no'):>4s}")
    print(f"\nreference row set: {len(reference_ids)} documents")
    print("\npaired differences, same resample scoring both detectors")
    for name, result in report["paired_differences"].items():
        print(f"  {name}: {result['difference']:+.4f} "
              f"[{result['ci_low']:+.4f}, {result['ci_high']:+.4f}] on {result['n']} documents"
              + ("  (contains zero)" if result["interval_contains_zero"] else ""))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
