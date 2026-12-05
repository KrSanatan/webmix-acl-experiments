#!/usr/bin/env python3
"""Redraw the original CAP figure from the historical result files.

The original figure was drawn by a script that is not part of this artifact, and its leftmost
bar carried 0.981: the in-domain AUROC from the ungrouped `StratifiedKFold` run recorded in
`historical/results/ablation_results.json`. The text, table and caption around it reported the
grouped value, 0.9885, so the bar disagreed with everything around it.
This script redraws the same five bars with every value read from a file in this tree, so the
figure can be regenerated and checked instead of taken on trust.

    python audit/scripts/make_length_confound_figure.py
    python audit/scripts/make_length_confound_figure.py --out /path/to/overleaf/fig.png

Sources, one per bar:

  Full SynDet-Lite   historical/results/classifier_results.json     metrics.roc_auc.mean
  Word-count only    historical/results/length_confound_analysis.json
                                                  word_count_only_auroc.logistic_regression.mean
  Residualized       same file, syndet_lite_length_residualized.auroc_mean
  Length-matched     same file, length_matched_subset.auroc_mean
  OOD                audit/results/ood/bootstrap_ci.json    syndet_lite.overall.auroc

The first four are 5-fold GroupKFold means over the 9,462-document in-domain set; `01_length_confound.py`
under historical/source/ is the runner for the middle three and it groups by seed id. The OOD bar is
a point estimate on the out-of-domain set, over the 1,428 documents where all five feature
families extracted. Needs matplotlib; see audit/requirements.txt.
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "audit/results/figures/fig_length_confound.png"

COLORS = ["#2171b5", "#a8b6c4", "#4a91c4", "#94bfdd", "#c1461f"]


def load(relative):
    path = ROOT / relative
    if not path.is_file():
        raise SystemExit(f"missing input: {relative}")
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def collect():
    classifier = load("historical/results/classifier_results.json")
    confound = load("historical/results/length_confound_analysis.json")
    ood = load("audit/results/ood/bootstrap_ci.json")
    return [
        ("Full\nSynDet-Lite", classifier["metrics"]["roc_auc"]["mean"]),
        ("Word-count\nonly", confound["word_count_only_auroc"]["logistic_regression"]["mean"]),
        ("Residualized", confound["syndet_lite_length_residualized"]["auroc_mean"]),
        ("Length-\nmatched", confound["length_matched_subset"]["auroc_mean"]),
        ("OOD\n(held-out gen.)", ood["results"]["syndet_lite"]["overall"]["auroc"]),
    ]


def draw(bars, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [label for label, _ in bars]
    values = [value for _, value in bars]

    figure, axes = plt.subplots(figsize=(11.0, 5.7))
    positions = range(len(values))
    axes.bar(positions, values, width=0.62, color=COLORS, edgecolor="#1a1a1a", linewidth=0.8)

    for position, value in zip(positions, values):
        axes.text(position, value + 0.008, f"{value:.3f}", ha="center", va="bottom",
                  fontsize=14, fontweight="bold")

    axes.axhline(0.5, color="#404040", linestyle="--", linewidth=1.2)
    axes.text(len(values) - 0.58, 0.508, "chance", ha="right", va="bottom",
              fontsize=12, color="#5a7fa5")

    axes.set_xticks(list(positions))
    axes.set_xticklabels(labels, fontsize=13)
    axes.set_ylim(0.47, 1.025)
    axes.set_ylabel("AUROC", fontsize=14)
    axes.tick_params(axis="y", labelsize=13)
    axes.set_title("SynDet-Lite AUROC as the length confound is progressively removed",
                   fontsize=15, pad=14)
    axes.yaxis.grid(True, linestyle=":", linewidth=0.7, color="#bfbfbf", alpha=0.8)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(out_path, dpi=145)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help=f"output PNG (default {DEFAULT_OUT.relative_to(ROOT)})")
    args = parser.parse_args(argv)

    bars = collect()
    for label, value in bars:
        print(f"{label.replace(chr(10), ' '):22s} {value:.4f}  -> printed as {value:.3f}")
    draw(bars, args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
