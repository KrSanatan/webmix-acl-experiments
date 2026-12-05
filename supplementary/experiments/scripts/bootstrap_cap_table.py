#!/usr/bin/env python3
"""Bootstrap intervals for every row of the cross-detector CAP table, and for the claims that rest on
a difference between two rows.

Why this exists. The release package's two detectors already had intervals, computed by
audit/scripts/ood_bootstrap_ci.py. The eleven other rows of the table carried point estimates,
and several sentences in the paper compare two of them, in one case across a gap of 0.005. A table
that invites comparison between rows has to say how well each row is resolved.

The resampling unit is chosen to match the dependence in each row set, which is the part of a bootstrap
that is easy to get quietly wrong:

  * Out of domain, every document is independent, and human and synthetic rows are resampled with
    replacement separately so each resample keeps the class balance. This is the convention the
    intervals already in the paper use, so those numbers stay comparable.
  * In domain, a source document and the rewrites derived from it share a component, and their scores
    are not independent. Resampling rows would treat 9,462 correlated rows as 9,462 independent ones
    and report an interval that is too narrow. Components are resampled instead, all rows of a drawn
    component entering together. A component holds both classes, so this draw is not stratified, and
    the realized class balance varies a little between resamples. That is the price of respecting the
    dependence, and it is the right price to pay: the alternative understates the width.

Paired comparisons apply one resample to both detectors after aligning by document id, which removes
the between-document variance that dominates an unpaired comparison. An interval containing zero means
the data does not separate the two runs.

The matched subset of CAP Step 3 is the one the caliper rule produces from the rows alone, so it is the
same subset for every detector on a given row set. It is held fixed and bootstrapped as its own row
set, which means the two intervals in a row are computed on different rows: their overlap is a
comparison, not a paired test.

2,000 resamples, seed 42, percentile endpoints. Deterministic given the seed. No network.

    python bootstrap_cap_table.py
"""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

import detector_scores as ds

RESAMPLES = 2000
SEED = 42
RESULTS = Path(__file__).resolve().parents[1] / "results"

# The comparisons the paper draws a conclusion from, by detector name.
PAIRS = [
    (
        "DetectGPT, GPT-2 + T5-small, 100 perturbations",
        "DetectGPT, GPT-2 + T5-small, 25 perturbations",
        "the prescribed 100-perturbation budget against a quarter of it, same 500 documents",
    ),
    (
        "Fast-DetectGPT, Falcon-7B pair",
        "Binoculars, Falcon-7B / Falcon-7B-Instruct (OOD)",
        "Fast-DetectGPT against Binoculars at Falcon-7B scale, same 1,478 documents",
    ),
    (
        "SynDet-Lite 19 features (in-domain, out-of-fold)",
        "log word count alone (in-domain, out-of-fold)",
        "the 19-feature ensemble against word count alone, same 9,462 in-domain rows",
    ),
]


def stratified_draws(labels, rng, draws):
    """Row resample matrix preserving class counts, for row sets of independent documents."""
    human = np.flatnonzero(labels == 0)
    synthetic = np.flatnonzero(labels == 1)
    return np.column_stack([
        rng.choice(human, size=(draws, human.size), replace=True),
        rng.choice(synthetic, size=(draws, synthetic.size), replace=True),
    ])


def cluster_draws(groups, rng, draws):
    """Component resample, all rows of a drawn component entering together."""
    unique, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == index) for index in range(unique.size)]
    out = []
    for _ in range(draws):
        picked = rng.choice(unique.size, size=unique.size, replace=True)
        out.append(np.concatenate([members[i] for i in picked]))
    return out


def interval(labels, scores, draws_iter):
    values = []
    for row in draws_iter:
        y = labels[row]
        if y.min() == y.max():
            continue
        values.append(roc_auc_score(y, scores[row]))
    values = np.asarray(values)
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "ci_low": float(np.percentile(values, 2.5)),
        "ci_high": float(np.percentile(values, 97.5)),
        "width": float(np.percentile(values, 97.5) - np.percentile(values, 2.5)),
        "resamples_used": int(values.size),
    }


def draws_for(detector, labels, groups, rng, subset=None):
    """The right resample for this row set: components in domain, stratified rows out of domain."""
    if detector.setting == "in_domain_out_of_fold":
        return cluster_draws(groups, rng, RESAMPLES), "components"
    return stratified_draws(labels, rng, RESAMPLES), "rows, stratified by class"


def main():
    detectors = ds.load_all()
    report = {
        "analysis": "bootstrap_intervals_for_every_row_of_the_cross_detector_cap_table",
        "resamples": RESAMPLES,
        "seed": SEED,
        "resampling_unit": {
            "in_domain_out_of_fold": (
                "components, drawn with replacement, all rows of a component together, since a source "
                "document and its rewrites are not independent; not stratified by class, because a "
                "component holds both"
            ),
            "ood_domain_shift": (
                "rows, human and synthetic drawn separately so the class balance is preserved"
            ),
        },
        "detectors": {},
        "paired_differences": {},
    }

    for detector in detectors:
        rng = np.random.default_rng(SEED)
        entry = {
            "detector": detector.name,
            "short_name": detector.short,
            "setting": detector.setting,
            "n": detector.n,
        }
        picks, unit = draws_for(detector, detector.labels, detector.groups, rng)
        entry["resampling_unit"] = unit
        entry["full_set"] = interval(detector.labels, detector.scores, picks)

        keep = detector.matched()
        if keep.size:
            rng_matched = np.random.default_rng(SEED)
            picks_matched, _ = draws_for(
                detector, detector.labels[keep], detector.groups[keep], rng_matched
            )
            entry["matched_subset"] = interval(
                detector.labels[keep], detector.scores[keep], picks_matched
            )
            entry["matched_subset"]["n"] = int(keep.size)
            entry["matching_moved_auroc_by"] = (
                entry["matched_subset"]["auroc"] - entry["full_set"]["auroc"]
            )
            entry["matched_interval_contains_full_set_auroc"] = bool(
                entry["matched_subset"]["ci_low"]
                <= entry["full_set"]["auroc"]
                <= entry["matched_subset"]["ci_high"]
            )
        report["detectors"][detector.short] = entry

    by_name = {d.name: d for d in detectors}
    for first_name, second_name, claim in PAIRS:
        first, second = by_name.get(first_name), by_name.get(second_name)
        if first is None or second is None:
            continue
        if set(first.ids.tolist()) != set(second.ids.tolist()):
            raise SystemExit(f"{first.short} and {second.short} scored different documents")
        order = {doc: i for i, doc in enumerate(second.ids)}
        take = np.asarray([order[doc] for doc in first.ids], dtype=int)
        if not np.array_equal(first.labels, second.labels[take]):
            raise SystemExit(f"{first.short} and {second.short} disagree on labels")
        aligned = second.scores[take]
        rng = np.random.default_rng(SEED)
        picks, unit = draws_for(first, first.labels, first.groups, rng)
        values = []
        for row in picks:
            y = first.labels[row]
            if y.min() == y.max():
                continue
            values.append(roc_auc_score(y, first.scores[row]) - roc_auc_score(y, aligned[row]))
        values = np.asarray(values)
        low, high = float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))
        report["paired_differences"][f"{first.short} minus {second.short}"] = {
            "claim": claim,
            "n": first.n,
            "resampling_unit": unit,
            "difference": first.auroc - float(roc_auc_score(first.labels, aligned)),
            "ci_low": low,
            "ci_high": high,
            "interval_contains_zero": bool(low <= 0.0 <= high),
            "resamples_used": int(values.size),
        }

    out = RESULTS / "bootstrap_cap_table.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    width = max(len(e["short_name"]) for e in report["detectors"].values())
    print(f"{'detector':{width}s} {'n':>5s} {'AUROC':>7s} {'95% CI':>17s} "
          f"{'S3 n':>5s} {'Step 3':>7s} {'95% CI':>17s} {'unit':>26s}")
    for entry in report["detectors"].values():
        full = entry["full_set"]
        matched = entry.get("matched_subset")
        line = (f"{entry['short_name']:{width}s} {entry['n']:5d} {full['auroc']:7.4f} "
                f"[{full['ci_low']:.4f}, {full['ci_high']:.4f}]")
        if matched:
            line += (f" {matched['n']:5d} {matched['auroc']:7.4f} "
                     f"[{matched['ci_low']:.4f}, {matched['ci_high']:.4f}]")
        print(f"{line} {entry['resampling_unit']:>26s}")

    print("\npaired differences")
    for name, result in report["paired_differences"].items():
        verdict = "contains zero" if result["interval_contains_zero"] else "excludes zero"
        print(f"  {name}: {result['difference']:+.4f} "
              f"[{result['ci_low']:+.4f}, {result['ci_high']:+.4f}] {verdict}")
        print(f"    {result['claim']}")

    moved = [e for e in report["detectors"].values()
             if e.get("matched_interval_contains_full_set_auroc") is False]
    print(f"\nrows whose full-set AUROC falls outside its own matched-subset interval: {len(moved)}")
    for entry in moved:
        print(f"  {entry['short_name']}: full {entry['full_set']['auroc']:.4f}, matched interval "
              f"[{entry['matched_subset']['ci_low']:.4f}, {entry['matched_subset']['ci_high']:.4f}]")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
