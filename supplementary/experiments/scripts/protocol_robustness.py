#!/usr/bin/env python3
"""Whether the protocol's own choices are load-bearing.

CAP as the paper defines it makes four choices that a reader is entitled to call arbitrary, and a
protocol proposed as a standing diagnostic has to show that its conclusions do not rest on them. This
script measures each one instead of defending it in prose.

  1. The caliper. Step 3 accepts a match when the word-count gap is at most max(5 words, 5 percent).
     Both constants were chosen before any detector was scored, but that is a claim about intent, not
     evidence. The tolerance is swept from exact equality to 20 percent, and the matched AUROC is
     reported at each setting alongside how many rows survive.
  2. The matching order. Greedy matching walks synthetic rows in ascending word count and takes the
     nearest unused human row. Walking them in the other order, or in a random order, produces a
     different subset. Descending order and five seeded permutations are reported.
  3. The residualization step. Step 2 subtracts a least-squares fit, which is not rank preserving, so
     its reading depends on how the score is written down; the paper reports this as a limitation of
     the protocol. This script computes the replacement that does not have the defect: concordance
     within word-count strata. For every pair of one human and one synthetic document in the same
     length decile, count whether the detector ranks them correctly, and pool over strata. It is an
     AUROC restricted to length-comparable pairs, so it depends only on ranks, it is invariant to any
     monotone rescaling of the score, and it uses every row rather than the subset a caliper admits.
     Where it and Step 2 disagree, Step 2 is the one at fault.
  4. The 500-document subsample. Three runs were too expensive to score on all 1,478 out-of-domain
     documents and used a class-balanced 500-document subsample instead. Whether that subsample is
     representative is checkable: every detector that did score all 1,478 is rescored on those same
     500 rows, and the two AUROCs compared.

Deterministic apart from the seeded permutations in check 2. No network, no fitting. Rows come from
detector_scores.py, which refuses to hand them over unless every AUROC matches the audited CAP output.

    python protocol_robustness.py
"""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

import detector_scores as ds

RESULTS = Path(__file__).resolve().parents[1] / "results"

# (label, words floor, fractional tolerance). The middle row is the protocol as published.
CALIPERS = [
    ("exact word count", 0, 0.0),
    ("max(1 word, 1%)", 1, 0.01),
    ("max(5 words, 5%)", 5, 0.05),
    ("max(10 words, 10%)", 10, 0.10),
    ("max(20 words, 20%)", 20, 0.20),
]
RANDOM_ORDERS = 5
SEED = 42
STRATA = 10


def stratified_concordance(labels, scores, lengths, strata=STRATA):
    """AUROC restricted to human/synthetic pairs that fall in the same word-count stratum.

    Strata are quantile bins of word count over all rows, so each holds about the same number of
    documents. Within a stratum every human/synthetic pair contributes 1 if the synthetic document
    scores higher, 0 if lower and 0.5 if the two tie. Pooling over strata weights each stratum by how
    many comparable pairs it contains, which is what an AUROC does within a stratum already.
    """
    edges = np.quantile(lengths, np.linspace(0, 1, strata + 1))
    edges[0] -= 1.0
    bins = np.digitize(lengths, edges[1:-1], right=True)
    concordant = 0.0
    pairs = 0
    per_stratum = []
    for index in range(strata):
        mask = bins == index
        y, s = labels[mask], scores[mask]
        human, synthetic = s[y == 0], s[y == 1]
        if human.size == 0 or synthetic.size == 0:
            per_stratum.append({
                "stratum": index,
                "n": int(mask.sum()),
                "words": [float(edges[index]), float(edges[index + 1])],
                "auroc": None,
                "reason": "one class is empty in this stratum",
            })
            continue
        # Pairwise comparison, ties at one half. n is small enough that the direct form is fine.
        wins = (synthetic[:, None] > human[None, :]).sum() + 0.5 * (
            synthetic[:, None] == human[None, :]
        ).sum()
        count = synthetic.size * human.size
        concordant += float(wins)
        pairs += int(count)
        per_stratum.append({
            "stratum": index,
            "n": int(mask.sum()),
            "words": [float(edges[index]), float(edges[index + 1])],
            "n_human": int(human.size),
            "n_synthetic": int(synthetic.size),
            "auroc": float(wins) / float(count),
        })
    return {
        "stratified_auroc": concordant / pairs if pairs else None,
        "comparable_pairs": pairs,
        "strata": per_stratum,
    }


def main():
    detectors = ds.load_all()
    rng_master = np.random.default_rng(SEED)
    report = {
        "analysis": "sensitivity_of_the_protocol_to_its_own_choices",
        "seed": SEED,
        "strata": STRATA,
        "caliper_settings": [
            {"label": label, "words": words, "fraction": fraction}
            for label, words, fraction in CALIPERS
        ],
        "detectors": {},
        "subsample_representativeness": {},
    }

    for detector in detectors:
        entry = {
            "detector": detector.name,
            "short_name": detector.short,
            "n": detector.n,
            "auroc": detector.auroc,
            "caliper_sweep": [],
            "matching_order": {},
        }

        for label, words, fraction in CALIPERS:
            keep = np.asarray(
                ds.caliper_match(detector.ids.tolist(), detector.labels.tolist(),
                                 detector.lengths.tolist(), words=words, fraction=fraction),
                dtype=int,
            )
            record = {"caliper": label, "n": int(keep.size)}
            if keep.size and detector.labels[keep].min() != detector.labels[keep].max():
                record["auroc"] = float(roc_auc_score(detector.labels[keep], detector.scores[keep]))
                record["mean_words_human"] = float(
                    detector.lengths[keep][detector.labels[keep] == 0].mean()
                )
                record["mean_words_synthetic"] = float(
                    detector.lengths[keep][detector.labels[keep] == 1].mean()
                )
            else:
                record["auroc"] = None
            entry["caliper_sweep"].append(record)

        orders = {}
        for name in ("ascending", "descending"):
            keep = np.asarray(
                ds.caliper_match(detector.ids.tolist(), detector.labels.tolist(),
                                 detector.lengths.tolist(), order=name),
                dtype=int,
            )
            orders[name] = {
                "n": int(keep.size),
                "auroc": float(roc_auc_score(detector.labels[keep], detector.scores[keep])),
            }
        randomized = []
        for draw in range(RANDOM_ORDERS):
            rng = np.random.default_rng(rng_master.integers(0, 2**32 - 1))
            keep = np.asarray(
                ds.caliper_match(detector.ids.tolist(), detector.labels.tolist(),
                                 detector.lengths.tolist(), order="random", rng=rng),
                dtype=int,
            )
            randomized.append({
                "draw": draw,
                "n": int(keep.size),
                "auroc": float(roc_auc_score(detector.labels[keep], detector.scores[keep])),
            })
        orders["random"] = randomized
        values = [orders["ascending"]["auroc"], orders["descending"]["auroc"]] + [
            r["auroc"] for r in randomized
        ]
        orders["spread_over_all_orders"] = float(max(values) - min(values))
        entry["matching_order"] = orders

        entry["stratified"] = stratified_concordance(
            detector.labels, detector.scores, detector.lengths
        )
        entry["stratified_minus_auroc"] = (
            entry["stratified"]["stratified_auroc"] - detector.auroc
            if entry["stratified"]["stratified_auroc"] is not None
            else None
        )
        report["detectors"][detector.short] = entry

    # ---- is the 500-document subsample representative? ----------------------------------------
    small = [d for d in detectors if d.n == 500]
    large = [d for d in detectors if d.n == 1478]
    if small and large:
        subsample_ids = set(small[0].ids.tolist())
        for other in small[1:]:
            if set(other.ids.tolist()) != subsample_ids:
                raise SystemExit("the 500-document runs do not share one subsample, refusing to guess")
        report["subsample_representativeness"] = {
            "note": (
                "every detector that scored all 1,478 out-of-domain documents, rescored on the same "
                "500 rows the three expensive runs used, so the subsample can be judged on detectors "
                "that saw both"
            ),
            "subsample_n": len(subsample_ids),
            "shared_by": [d.short for d in small],
            "detectors": {},
        }
        for detector in large:
            mask = np.isin(detector.ids, list(subsample_ids))
            if mask.sum() == 0:
                continue
            full = detector.auroc
            on_subsample = float(roc_auc_score(detector.labels[mask], detector.scores[mask]))
            report["subsample_representativeness"]["detectors"][detector.short] = {
                "n_on_subsample": int(mask.sum()),
                "auroc_all_1478": full,
                "auroc_on_the_500": on_subsample,
                "difference": on_subsample - full,
            }

    out = RESULTS / "protocol_robustness.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    width = max(len(e["short_name"]) for e in report["detectors"].values())
    print("caliper sweep, matched AUROC (n)")
    print(f"{'detector':{width}s} " + " ".join(f"{label:>19s}" for label, _, _ in CALIPERS))
    for entry in report["detectors"].values():
        cells = []
        for record in entry["caliper_sweep"]:
            cells.append(f"{record['auroc']:.3f} ({record['n']:5d})" if record["auroc"] is not None
                         else "        na       ")
        print(f"{entry['short_name']:{width}s} " + " ".join(f"{c:>19s}" for c in cells))

    print(f"\nmatching order, AUROC spread over ascending, descending and {RANDOM_ORDERS} random orders")
    for entry in report["detectors"].values():
        order = entry["matching_order"]
        print(f"{entry['short_name']:{width}s} ascending {order['ascending']['auroc']:.4f}  "
              f"descending {order['descending']['auroc']:.4f}  "
              f"spread {order['spread_over_all_orders']:.4f}")

    print(f"\nlength-stratified concordance, {STRATA} word-count strata, rank invariant")
    print(f"{'detector':{width}s} {'AUROC':>7s} {'stratified':>11s} {'change':>8s} {'pairs':>12s}")
    for entry in report["detectors"].values():
        stratified = entry["stratified"]["stratified_auroc"]
        print(f"{entry['short_name']:{width}s} {entry['auroc']:7.4f} "
              f"{stratified:11.4f} {entry['stratified_minus_auroc']:+8.4f} "
              f"{entry['stratified']['comparable_pairs']:12,d}")

    if report["subsample_representativeness"]:
        print("\nthe 500-document subsample, judged on detectors that scored all 1,478")
        for name, record in report["subsample_representativeness"]["detectors"].items():
            print(f"{name:{width}s} all 1,478 {record['auroc_all_1478']:.4f}  "
                  f"on the 500 {record['auroc_on_the_500']:.4f}  "
                  f"difference {record['difference']:+.4f}")

    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
