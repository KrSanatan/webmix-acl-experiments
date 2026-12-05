#!/usr/bin/env python3
"""Per-domain OOD AUROC with bootstrap confidence intervals, from the retained per-document scores.

Why this script exists. The original analysis reported a per-domain OOD table and a bootstrap CI table
for SynDet-Lite and RoBERTa, and the runner that produced the intervals was not retained. The
per-document scores were, so the whole table can be recomputed and checked rather than trusted.
`historical/results/bootstrap_ci_results.json` from the original tree reports different values
(overall SynDet-Lite 0.600 [0.571, 0.629] against 0.566 from the retained per-document scores); it
was computed on a different row set, and no table here comes from it.

The recomputation also exposes something the original table hid: the two detectors are not scored
on the same documents. SynDet-Lite needs all five feature families to extract, so it covers 1,428
of the 1,478 OOD documents, while RoBERTa reads text directly and covers all 1,478. The n column
in that table gave the RoBERTa counts for every row.

It also computes CAP Step 4, the correlation between a domain's human/synthetic length ratio and
that domain's AUROC, for both detectors. The original analysis quoted 0.92 for SynDet-Lite with no
retained computation; on the four per-domain values in the table it is 0.97.

    python audit/scripts/ood_bootstrap_ci.py

Reads `historical/results/ood_eval_v2/*_predictions.csv` and the per-domain length ratios in
`historical/results/multigen_ood_results.json`. No model loading, no network.

Limitations:

1. The interval is a percentile bootstrap over documents, so it captures sampling variation in the
   evaluation set and nothing else. It says nothing about variation across training seeds,
   generators or prompts.
2. Resampling is seeded here (default 42), so this run is reproducible. The earlier table used
   an unknown seed, which is why agreement is to about 0.005 rather than exact.
3. Resamples that come back single-class are discarded rather than scored; with these class
   balances that is rare, and the count is reported.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
from sklearn.metrics import roc_auc_score

DETECTORS = {
    "syndet_lite": "historical/results/ood_eval_v2/syndet_ood_v2_predictions.csv",
    "roberta": "historical/results/ood_eval_v2/roberta_ood_v2_predictions.csv",
}
# Human/synthetic word-count ratio per domain, for CAP Step 4. These come from the generator subset
# the OOD table reports, the "SambaNova (original)" entry of multigen_ood_results.json.
LENGTH_RATIOS = "historical/results/multigen_ood_results.json"


def load(path):
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for column in ("id", "domain", "is_synthetic", "prob_synthetic"):
            if column not in row or row[column] in (None, ""):
                raise SystemExit(f"{path.name}: row {row.get('id')} lacks {column}")
    identifiers = [row["id"] for row in rows]
    if len(set(identifiers)) != len(identifiers):
        raise SystemExit(f"{path.name}: duplicate ids")
    return {
        "ids": identifiers,
        "y": np.array([int(row["is_synthetic"]) for row in rows]),
        "p": np.array([float(row["prob_synthetic"]) for row in rows]),
        "domain": np.array([row["domain"] for row in rows]),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def interval(y, p, resamples, generator):
    values, degenerate = [], 0
    index = np.arange(y.size)
    for _ in range(resamples):
        drawn = generator.choice(index, y.size, replace=True)
        if y[drawn].min() == y[drawn].max():
            degenerate += 1
            continue
        values.append(roc_auc_score(y[drawn], p[drawn]))
    low, high = np.percentile(values, [2.5, 97.5])
    return {"auroc": float(roc_auc_score(y, p)), "ci95": [float(low), float(high)],
            "n": int(y.size), "n_synthetic": int(y.sum()),
            "resamples_used": len(values), "resamples_discarded_single_class": degenerate}


def step4_correlation(results):
    """CAP Step 4: per-domain H/S length ratio against per-domain AUROC, for each detector."""
    with (Path(LENGTH_RATIOS)).open(encoding="utf-8") as handle:
        multigen = json.load(handle)
    original = next(entry for entry in multigen if entry["generator"].startswith("SambaNova"))
    ratios = {domain: values["hs_ratio"] for domain, values in original["domains"].items()}

    output = {"length_ratio_source": LENGTH_RATIOS,
              "length_ratio_generator_subset": original["generator"],
              "hs_ratio_by_domain": ratios,
              "reading": "Four observations. The correlation is descriptive; it carries no "
                         "inferential weight, and the AUROC spread matters as much as the sign.",
              "by_detector": {}}
    for detector, entry in results.items():
        domains = sorted(ratios)
        x = np.array([ratios[domain] for domain in domains])
        y = np.array([entry["by_domain"][domain]["auroc"] for domain in domains])
        output["by_detector"][detector] = {
            "domains": domains,
            "pearson_r": float(np.corrcoef(x, y)[0, 1]),
            "auroc_range": float(y.max() - y.min()),
            "n_domains": len(domains),
        }
        print(f"{detector}: CAP step 4 r = {output['by_detector'][detector]['pearson_r']:.4f} "
              f"over {len(domains)} domains, AUROC range "
              f"{output['by_detector'][detector]['auroc_range']:.3f}", flush=True)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="audit/results/ood/bootstrap_ci.json")
    args = parser.parse_args(argv)

    results, coverage = {}, {}
    for detector, path in DETECTORS.items():
        data = load(path)
        generator = np.random.default_rng(args.seed)
        entry = {"source_csv": path, "source_sha256": data["sha256"], "by_domain": {}}
        for domain in sorted(set(data["domain"].tolist())):
            mask = data["domain"] == domain
            entry["by_domain"][domain] = interval(data["y"][mask], data["p"][mask],
                                                  args.resamples, generator)
        entry["overall"] = interval(data["y"], data["p"], args.resamples, generator)
        results[detector] = entry
        coverage[detector] = {"n_scored": len(data["ids"]),
                              "by_domain": {d: int((data["domain"] == d).sum())
                                            for d in sorted(set(data["domain"].tolist()))}}
        print(f"{detector}: overall {entry['overall']['auroc']:.4f} "
              f"[{entry['overall']['ci95'][0]:.3f}, {entry['overall']['ci95'][1]:.3f}] "
              f"on {entry['overall']['n']} documents", flush=True)

    shared = set(load(DETECTORS["syndet_lite"])["ids"]) & set(load(DETECTORS["roberta"])["ids"])
    payload = {
        "analysis": "per_domain_ood_auroc_with_percentile_bootstrap_ci",
        "resamples": args.resamples, "seed": args.seed,
        "results": results,
        "cap_step4_length_ratio_vs_auroc": step4_correlation(results),
        "coverage": coverage,
        "documents_scored_by_both_detectors": len(shared),
        "reading": "SynDet-Lite is scored on the documents where all five feature families "
                   "extracted, RoBERTa on every document. The n columns differ for that reason, "
                   "and a difference between the two detectors on this table mixes a difference "
                   "of method with a difference of row set.",
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "platform": platform.platform()},
        "limitations": [
            "Percentile bootstrap over documents only; no variation across seeds or generators.",
            "Seeded resampling, so this run is reproducible; the earlier table used an unknown "
            "seed and agrees to about 0.005.",
            "Single-class resamples are discarded rather than scored; the count is reported.",
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"saved -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
