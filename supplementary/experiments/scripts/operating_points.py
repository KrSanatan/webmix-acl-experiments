#!/usr/bin/env python3
"""What every detector does at an operating point a platform could actually deploy.

Why this exists. The paper reports AUROC throughout, which is the right summary for asking whether a
detector's ranking of documents carries signal, and the wrong summary for asking whether anyone could
switch it on. AUROC averages over every threshold, including thresholds no operator would choose. A
service that screens user text has to hold false accusations of a human writer to something like one
in a hundred, and at that end of the curve a detector with a respectable AUROC can be close to
useless. Reporting only AUROC leaves that unsaid, so this script says it.

What it computes, for all thirteen detectors with retained per-document scores:

  * True-positive rate at a false-positive rate of at most 1, 5 and 10 percent, on the full row set
    and on the CAP Step 3 length-matched subset. The threshold is chosen on the same rows it is
    evaluated on, which is optimistic: a real deployment picks the threshold on other data and does
    worse. Every number here is therefore an upper bound on deployed behaviour.
  * A threshold that does transfer, for the one detector where both sides exist. SynDet-Lite has
    retained in-domain out-of-fold probabilities and retained out-of-domain probabilities from the
    same model, so a threshold set to 1 percent false positives in domain can be carried across and
    the realized false-positive and true-positive rates measured. This is the deployment version of
    the paper's collapse claim: not a drop in a ranking statistic, but a threshold that stops meaning
    what it meant.

Reading the output. A low TPR at 1 percent FPR is not evidence against the paper's argument; it is
what short-form detection looks like, and the honest version of the same claim. What matters for the
paper's argument is the comparison between the full row set and the matched subset, and between
in-domain and transferred thresholds.

Deterministic: no sampling, no fitting, no network. Rows come from detector_scores.py, which refuses
to hand them over unless every AUROC matches the audited CAP output.

    python operating_points.py
"""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_curve

import detector_scores as ds

TARGET_FPRS = (0.01, 0.05, 0.10)
RESULTS = Path(__file__).resolve().parents[1] / "results"


def tpr_at_fpr(labels, scores, target):
    """Largest TPR available without exceeding `target` false-positive rate, and its threshold."""
    fpr, tpr, thresholds = roc_curve(labels, scores)
    allowed = fpr <= target + 1e-12
    if not allowed.any():
        return None
    index = int(np.flatnonzero(allowed)[-1])
    return {
        "tpr": float(tpr[index]),
        "fpr": float(fpr[index]),
        "threshold": float(thresholds[index]),
    }


def rates_at_threshold(labels, scores, threshold):
    """Realized rates when a threshold decided elsewhere is applied here."""
    flagged = scores >= threshold
    human = labels == 0
    synthetic = labels == 1
    return {
        "threshold": float(threshold),
        "fpr": float(flagged[human].mean()),
        "tpr": float(flagged[synthetic].mean()),
        "n_human": int(human.sum()),
        "n_synthetic": int(synthetic.sum()),
    }


def main():
    detectors = ds.load_all()
    report = {
        "analysis": "operating_points_for_every_detector_with_retained_per_document_scores",
        "target_false_positive_rates": list(TARGET_FPRS),
        "caveat": (
            "the threshold for each target rate is chosen on the same rows it is scored on, so every "
            "true-positive rate here is an upper bound on what the same detector would do at a "
            "threshold chosen on other data"
        ),
        "detectors": {},
        "threshold_transfer": {},
    }

    for detector in detectors:
        entry = {
            "detector": detector.name,
            "short_name": detector.short,
            "setting": detector.setting,
            "n": detector.n,
            "auroc": detector.auroc,
            "full_set": {},
            "matched_subset": {},
        }
        for target in TARGET_FPRS:
            entry["full_set"][f"tpr_at_fpr_{target:g}"] = tpr_at_fpr(
                detector.labels, detector.scores, target
            )
        keep = detector.matched()
        if keep.size:
            entry["matched_subset"]["n"] = int(keep.size)
            for target in TARGET_FPRS:
                entry["matched_subset"][f"tpr_at_fpr_{target:g}"] = tpr_at_fpr(
                    detector.labels[keep], detector.scores[keep], target
                )
        report["detectors"][detector.short] = entry

    # ---- the one threshold that can actually be carried across ------------------------------
    by_name = {d.name: d for d in detectors}
    pairs = [
        (
            "SynDet-Lite 19 features (in-domain, out-of-fold)",
            "SynDet-Lite 19 features, ported extractors (OOD)",
            "the 19-feature ensemble's own probability, in domain and out of domain, with one feature "
            "implementation on both sides",
        ),
        (
            "SynDet-Lite 19 features (in-domain, out-of-fold)",
            "SynDet-Lite 19 features (OOD)",
            "the same carry-over onto the shipped out-of-domain predictions, which a second feature "
            "implementation produced; kept for comparison, not to be read as a transfer measurement",
        ),
    ]
    for source_name, target_name, description in pairs:
        source, target = by_name.get(source_name), by_name.get(target_name)
        if source is None or target is None:
            continue
        transfer = {"description": description, "from": source.short, "to": target.short}
        for rate in TARGET_FPRS:
            chosen = tpr_at_fpr(source.labels, source.scores, rate)
            if chosen is None:
                continue
            transfer[f"threshold_set_at_fpr_{rate:g}"] = {
                "in_domain": {
                    "threshold": chosen["threshold"],
                    "fpr": chosen["fpr"],
                    "tpr": chosen["tpr"],
                },
                "carried_out_of_domain": rates_at_threshold(
                    target.labels, target.scores, chosen["threshold"]
                ),
            }
        report["threshold_transfer"][f"{source.short} to {target.short}"] = transfer

    out = RESULTS / "operating_points.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    width = max(len(e["short_name"]) for e in report["detectors"].values())
    print(f"{'detector':{width}s} {'n':>5s} {'AUROC':>6s} "
          f"{'TPR@1%':>7s} {'TPR@5%':>7s} {'TPR@10%':>8s} | matched {'TPR@1%':>7s} {'TPR@5%':>7s}")
    for entry in report["detectors"].values():
        full, matched = entry["full_set"], entry["matched_subset"]

        def cell(block, target):
            value = block.get(f"tpr_at_fpr_{target:g}")
            return f"{value['tpr']:7.3f}" if value else "     na"

        line = (f"{entry['short_name']:{width}s} {entry['n']:5d} {entry['auroc']:6.3f} "
                f"{cell(full, 0.01)} {cell(full, 0.05)} {cell(full, 0.10):>8s}")
        if matched:
            line += f" | {matched['n']:7d} {cell(matched, 0.01)} {cell(matched, 0.05)}"
        print(line)

    for label, transfer in report["threshold_transfer"].items():
        print(f"\nthreshold transfer, {label}")
        for rate in TARGET_FPRS:
            block = transfer.get(f"threshold_set_at_fpr_{rate:g}")
            if not block:
                continue
            here, there = block["in_domain"], block["carried_out_of_domain"]
            print(f"  set for {rate:.0%} false positives in domain (threshold {here['threshold']:.4f}): "
                  f"in domain FPR {here['fpr']:.3f} TPR {here['tpr']:.3f}; "
                  f"out of domain FPR {there['fpr']:.3f} TPR {there['tpr']:.3f}")

    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
