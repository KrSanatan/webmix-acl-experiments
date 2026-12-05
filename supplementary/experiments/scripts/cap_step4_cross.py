#!/usr/bin/env python3
"""CAP Step 4 for every detector, and the score-to-length correlation for every detector.

Two gaps this closes.

Step 4 correlates a detector's per-domain AUROC with that domain's human-to-synthetic word-count ratio.
Step 4 does not need a detector that can be retrained. It needs a per-document score and a domain label, and every staged out-of-domain score file carries both.
It is reported here for every out-of-domain configuration instead of one. Four domains is four points, so
the correlation is descriptive and nothing is inferred from it; what carries weight is the ordering, and
in particular whether a detector's per-domain AUROC follows the length ratio or ignores it. Across the
configurations it does not: the values run from -0.58 to +0.96, and they do not separate the detectors
the other CAP steps separate, which is why the paper reports Step 4 as unreliable.

The score-to-length correlation was printed for the judge, Binoculars, Fast-DetectGPT and DetectGPT but
not for the two detectors whose length independence the paper's positive claim rests on, RoBERTa and the
statistical ensemble, even though their scores were retained. It is reported here for every one.
Spearman is the one to read, because it depends only on ranks and so is invariant to the monotone
rescalings that move a Pearson correlation on a saturated probability; Pearson is printed beside it.

Each per-domain cell also carries a 95% percentile interval, from 2,000 resamples of its own rows
stratified by class at seed 42, because a per-domain cell can hold as few as 45 documents of a class and
the paper compares cells across detectors. No fitting and no network; the only randomness is that seeded
resample.

    python cap_step4_cross.py
"""

import json
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

import bootstrap_cap_table as bs
import detector_scores as ds

RESULTS = Path(__file__).resolve().parents[1] / "results"
OOD_BENCH = ds.WEBMIX / "data/ood_v2/ood_large_benchmark.jsonl"
MIN_PER_CLASS = 20  # below this a per-domain AUROC is too noisy to print


def domain_map():
    mapping = {}
    for line in OOD_BENCH.open(encoding="utf-8"):
        row = json.loads(line)
        mapping[row["id"]] = row["domain"]
    return mapping


def main():
    detectors = ds.load_all()
    domains = domain_map()
    report = {
        "analysis": "cap_step4_and_score_to_length_correlation_for_every_retained_detector",
        "note": (
            "Step 4 needs a per-document score and a domain label and no retraining, so it applies to "
            "every out-of-domain detector whose scores were retained; four domains carry no inferential "
            "weight and the correlation is reported as descriptive"
        ),
        "min_per_class_for_a_domain_cell": MIN_PER_CLASS,
        "detectors": {},
    }

    for detector in detectors:
        entry = {
            "detector": detector.name,
            "short_name": detector.short,
            "setting": detector.setting,
            "n": detector.n,
            "auroc": detector.auroc,
            "score_to_word_count": {
                "spearman": float(spearmanr(detector.scores, detector.lengths).statistic),
                "pearson": float(pearsonr(detector.scores, detector.lengths).statistic),
                "note": "positive means the detector calls longer documents more synthetic",
            },
        }

        if detector.setting != "in_domain_out_of_fold":
            per_domain = {}
            labels_by_domain = {}
            for index, doc in enumerate(detector.ids):
                labels_by_domain.setdefault(domains.get(doc, "unknown"), []).append(index)
            for name, rows in sorted(labels_by_domain.items()):
                rows = np.asarray(rows, dtype=int)
                y = detector.labels[rows]
                if int((y == 0).sum()) < MIN_PER_CLASS or int((y == 1).sum()) < MIN_PER_CLASS:
                    per_domain[name] = {"n": int(rows.size), "auroc": None,
                                        "reason": "too few documents of one class"}
                    continue
                words = detector.lengths[rows]
                draws = bs.stratified_draws(y, np.random.default_rng(bs.SEED), bs.RESAMPLES)
                bounds = bs.interval(y, detector.scores[rows], draws)
                per_domain[name] = {
                    "n": int(rows.size),
                    "n_human": int((y == 0).sum()),
                    "n_synthetic": int((y == 1).sum()),
                    "auroc": float(roc_auc_score(y, detector.scores[rows])),
                    "ci_low": bounds["ci_low"],
                    "ci_high": bounds["ci_high"],
                    "resamples_used": bounds["resamples_used"],
                    "resampling_unit": "rows of this domain, stratified by class",
                    "mean_words_human": float(words[y == 0].mean()),
                    "mean_words_synthetic": float(words[y == 1].mean()),
                    "hs_word_ratio": float(words[y == 0].mean() / words[y == 1].mean()),
                    "word_count_alone_auroc": float(roc_auc_score(y, -words)),
                }
            usable = [(v["hs_word_ratio"], v["auroc"]) for v in per_domain.values()
                      if v.get("auroc") is not None]
            entry["step4"] = {
                "per_domain": per_domain,
                "n_domains_used": len(usable),
                "auroc_spread": (max(a for _, a in usable) - min(a for _, a in usable))
                if usable else None,
            }
            if len(usable) >= 3:
                ratios = np.asarray([r for r, _ in usable])
                aurocs = np.asarray([a for _, a in usable])
                entry["step4"]["pearson_ratio_vs_auroc"] = float(pearsonr(ratios, aurocs).statistic)
                entry["step4"]["spearman_ratio_vs_auroc"] = float(spearmanr(ratios, aurocs).statistic)
        report["detectors"][detector.short] = entry

    out = RESULTS / "cap_step4_cross.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    width = max(len(e["short_name"]) for e in report["detectors"].values())
    print(f"score-to-word-count correlation, all {len(report['detectors'])} configurations")
    print(f"{'detector':{width}s} {'AUROC':>7s} {'Spearman':>9s} {'Pearson':>8s}")
    for entry in report["detectors"].values():
        c = entry["score_to_word_count"]
        print(f"{entry['short_name']:{width}s} {entry['auroc']:7.4f} "
              f"{c['spearman']:9.3f} {c['pearson']:8.3f}")

    ood = [e for e in report["detectors"].values() if "step4" in e]
    names = sorted({d for e in ood for d in e["step4"]["per_domain"]})
    print("\nCAP Step 4, per-domain AUROC out of domain")
    print(f"{'detector':{width}s} " + " ".join(f"{n[:12]:>12s}" for n in names)
          + f" {'spread':>7s} {'r(ratio)':>9s}")
    for entry in ood:
        cells = []
        for name in names:
            cell = entry["step4"]["per_domain"].get(name)
            cells.append(f"{cell['auroc']:12.3f}" if cell and cell.get("auroc") is not None
                         else f"{'na':>12s}")
        spread = entry["step4"]["auroc_spread"]
        r = entry["step4"].get("pearson_ratio_vs_auroc")
        print(f"{entry['short_name']:{width}s} " + " ".join(cells)
              + f" {spread:7.3f}" + (f" {r:9.2f}" if r is not None else f" {'na':>9s}"))

    first = ood[0]["step4"]["per_domain"] if ood else {}
    print("\nhuman-to-synthetic word-count ratio per domain (a property of the rows, not the detector)")
    for name in names:
        cell = first.get(name)
        if cell and cell.get("hs_word_ratio") is not None:
            print(f"  {name:16s} n {cell['n']:5d}  human {cell['mean_words_human']:6.1f}  "
                  f"synthetic {cell['mean_words_synthetic']:6.1f}  ratio {cell['hs_word_ratio']:.2f}")

    print("\nper-domain AUROC with 95% intervals, the rows each detector covers")
    for entry in ood:
        print(f"  {entry['short_name']}")
        for name in names:
            cell = entry["step4"]["per_domain"].get(name)
            if not cell or cell.get("auroc") is None:
                continue
            print(f"    {name:16s} n {cell['n']:5d}  {cell['auroc']:.4f} "
                  f"[{cell['ci_low']:.4f}, {cell['ci_high']:.4f}]  ratio {cell['hs_word_ratio']:.3f}  "
                  f"word count alone {cell['word_count_alone_auroc']:.4f}")

    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
