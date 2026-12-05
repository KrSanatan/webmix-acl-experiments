#!/usr/bin/env python3
"""The paper's two figures, regenerated from the result files in this package.

The shipped out-of-domain predictions come from a second feature implementation (Appendix on
implementation disagreement), so neither figure is drawn from them. The bars and points come from the
recomputations in results/, so every value in a figure is a value in a JSON file that ships beside it:

  fig_length_confound.png   CAP applied to the nineteen-feature ensemble in three settings, from
                            bootstrap_cap_table.json, cap_cross_detector.json, ood_common_rows.json and
                            recompute_original_gen.json.
  fig_ood_domain_length.png per-domain AUROC out of domain, and CAP Step 4 read on the four
                            out-of-domain domains and on the four categories of the inversion split,
                            from recompute_syndet_ood.json, cap_step4_cross.json and
                            recompute_original_gen.json.

    python make_paper_figures.py [--out DIR]

Writes the two PNGs and prints every number it drew, so the paper text can be checked against them.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments/results"
PAPER = ROOT / "paper"

INK = "#1f2933"
BLUE = "#2f6f9f"
GREY = "#9aa5b1"
RED = "#b23a48"
GREEN = "#3f7d5c"


def load(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def pearson(x, y):
    return float(np.corrcoef(np.asarray(x, float), np.asarray(y, float))[0, 1])


def spearman(x, y):
    rx = np.argsort(np.argsort(np.asarray(x, float)))
    ry = np.argsort(np.argsort(np.asarray(y, float)))
    return pearson(rx, ry)


def length_confound_figure(out_dir):
    boot = load("bootstrap_cap_table.json")["detectors"]
    cross = {row["detector"]: row for row in load("cap_cross_detector.json")["detectors"]}
    shared = {row["detector"]: row for row in load("ood_common_rows.json")["detectors"]}
    inversion = load("recompute_original_gen.json")["feature_sets"]["full19"]["all_rows"]

    def bar(label, value, low=None, high=None, colour=BLUE):
        return {"label": label, "value": value, "low": low, "high": high, "colour": colour}

    ind = boot["SynDet-Lite, 19 features (in-domain)"]
    ind_wc = boot["Word count alone (positive control)"]
    ind_res = boot["SynDet-Lite, residualized features (in-domain)"]
    ood = boot["SynDet-Lite 19 features, ported extractors (OOD)"]
    ood_shipped = boot["SynDet-Lite, 19 features (OOD)"]
    ood_wc = shared["Word count alone (shorter is synthetic)"]["shared_rows"]

    panels = [
        ("In domain, out of fold\n9,462 rewrite documents", [
            bar("19\nfeatures", ind["full_set"]["auroc"],
                ind["full_set"]["ci_low"], ind["full_set"]["ci_high"]),
            bar("word count\nalone", ind_wc["full_set"]["auroc"],
                ind_wc["full_set"]["ci_low"], ind_wc["full_set"]["ci_high"], GREY),
            bar("Step 2:\nresidualized", ind_res["full_set"]["auroc"],
                ind_res["full_set"]["ci_low"], ind_res["full_set"]["ci_high"]),
            bar("Step 3:\nmatched", ind["matched_subset"]["auroc"],
                ind["matched_subset"]["ci_low"], ind["matched_subset"]["ci_high"], GREEN),
        ]),
        ("Out of domain, four domains\n1,074 documents", [
            bar("19\nfeatures", ood["full_set"]["auroc"],
                ood["full_set"]["ci_low"], ood["full_set"]["ci_high"]),
            bar("word count\nalone", ood_wc["auroc"], ood_wc["ci_low"], ood_wc["ci_high"], GREY),
            bar("Step 3:\nmatched", ood["matched_subset"]["auroc"],
                ood["matched_subset"]["ci_low"], ood["matched_subset"]["ci_high"], GREEN),
            bar("second\nimplementation", ood_shipped["full_set"]["auroc"],
                ood_shipped["full_set"]["ci_low"], ood_shipped["full_set"]["ci_high"], RED),
        ]),
        ("Length relationship inverted\n680 original generations", [
            bar("19\nfeatures", inversion["auroc"],
                inversion["bootstrap"]["ci_low"], inversion["bootstrap"]["ci_high"]),
            bar("word count\nalone",
                inversion["step1_word_count_only_auroc_shorter_is_synthetic"],
                inversion["word_count_bootstrap"]["ci_low"],
                inversion["word_count_bootstrap"]["ci_high"], GREY),
            bar("Step 3:\nmatched", inversion["step3_matched"]["auroc"], None, None, GREEN),
        ]),
    ]

    widths = [len(bars) for _, bars in panels]
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.5), gridspec_kw={"width_ratios": widths})
    for ax, (title, bars) in zip(axes, panels):
        x = np.arange(len(bars))
        values = [b["value"] for b in bars]
        errs = np.zeros((2, len(bars)))
        for i, b in enumerate(bars):
            if b["low"] is not None:
                errs[0, i] = b["value"] - b["low"]
                errs[1, i] = b["high"] - b["value"]
        ax.bar(x, values, color=[b["colour"] for b in bars], width=0.62,
               yerr=errs, capsize=3, error_kw={"ecolor": INK, "elinewidth": 0.9})
        ax.axhline(0.5, color=INK, linewidth=0.8, linestyle=":")
        for i, b in enumerate(bars):
            ax.text(i, b["value"] + 0.035, f"{b['value']:.3f}", ha="center", va="bottom",
                    fontsize=8.5, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels([b["label"] for b in bars], fontsize=8)
        ax.set_ylim(0.0, 1.12)
        ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.set_title(title, fontsize=9, color=INK)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("AUROC", fontsize=9)
    for ax in axes[1:]:
        ax.set_yticklabels([])
    fig.tight_layout()
    path = out_dir / "fig_length_confound.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)

    print(f"wrote {path}")
    for title, bars in panels:
        print("  " + title.replace("\n", ", "))
        for b in bars:
            interval = "" if b["low"] is None else f" [{b['low']:.4f}, {b['high']:.4f}]"
            print(f"    {b['label'].replace(chr(10), ' '):28s} {b['value']:.4f}{interval}")
    print(f"  Step 2 on ranks, in domain: "
          f"{cross['SynDet-Lite 19 features (in-domain, out-of-fold)']['step2_rank_residualized_on_log_word_count_auroc']:.4f}")


def step4_figure(out_dir):
    ported = load("recompute_syndet_ood.json")["feature_sets"]
    step4 = load("cap_step4_cross.json")["detectors"]
    inversion = load("recompute_original_gen.json")["feature_sets"]

    domains = ["ag_news", "amazon_reviews", "dbpedia", "imdb"]
    pretty = {"ag_news": "AG News", "amazon_reviews": "Amazon", "dbpedia": "DBpedia", "imdb": "IMDb"}

    ported19 = ported["full19"]["out_of_domain"]["per_domain"]
    shipped = step4["SynDet-Lite, 19 features (OOD)"]["step4"]["per_domain"]
    roberta = step4["RoBERTa-base, fine-tuned (OOD)"]["step4"]["per_domain"]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.6))

    ax = axes[0]
    x = np.arange(len(domains))
    width = 0.27
    ax.bar(x - width, [ported19[d]["auroc"] for d in domains], width, color=BLUE,
           label="19 features, training-time extractors")
    ax.bar(x, [shipped[d]["auroc"] for d in domains], width, color=RED,
           label="19 features, second implementation")
    ax.bar(x + width, [roberta[d]["auroc"] for d in domains], width, color=GREY,
           label="RoBERTa-base, fine-tuned")
    ax.axhline(0.5, color=INK, linewidth=0.8, linestyle=":")
    ax.set_xticks(x)
    ax.set_xticklabels([pretty[d] for d in domains], fontsize=8.5)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("AUROC", fontsize=9)
    ax.set_title("Per-domain AUROC out of domain", fontsize=9, color=INK)
    ax.legend(fontsize=7.5, frameon=False, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)

    ax = axes[1]
    ood_ratio, ood_auroc = [], []
    for d in domains:
        cell = ported19[d]
        ood_ratio.append(cell["mean_words_human"] / cell["mean_words_synthetic"])
        ood_auroc.append(cell["auroc"])
    inv = inversion["full19"]["all_rows"]["per_category"]
    inv_ratio, inv_auroc, inv_labels, inv_small = [], [], [], []
    for name, cell in inv.items():
        inv_ratio.append(cell["mean_words_human"] / cell["mean_words_synthetic"])
        inv_auroc.append(cell["auroc"])
        inv_labels.append(name.replace("_", " "))
        inv_small.append(cell["n_human"] < 10)
    inv15 = inversion["verified15"]["all_rows"]["per_category"]
    r15 = pearson([c["mean_words_human"] / c["mean_words_synthetic"] for c in inv15.values()],
                  [c["auroc"] for c in inv15.values()])

    # Hand-placed so that no label sits on a marker, the legend or another label.
    offsets = {
        "AG News": (-7, 7, "right"), "DBpedia": (7, -11, "left"),
        "Amazon": (7, 2, "left"), "IMDb": (-7, 7, "right"),
        "blog post": (7, 2, "left"), "product review": (7, 2, "left"),
        "qa explanation": (7, 5, "left"), "news article*": (7, -9, "left"),
    }

    def annotate(name, xv, yv):
        dx, dy, ha = offsets[name]
        ax.annotate(name, (xv, yv), textcoords="offset points", xytext=(dx, dy),
                    fontsize=7.5, color=INK, ha=ha)

    r_ood = pearson(ood_ratio, ood_auroc)
    r_inv = pearson(inv_ratio, inv_auroc)
    ax.scatter(ood_ratio, ood_auroc, s=42, color=BLUE, marker="o",
               label=f"four out-of-domain domains (Pearson {r_ood:+.2f})")
    for xv, yv, name in zip(ood_ratio, ood_auroc, [pretty[d] for d in domains]):
        annotate(name, xv, yv)
    for xv, yv, name, small in zip(inv_ratio, inv_auroc, inv_labels, inv_small):
        ax.scatter([xv], [yv], s=42, marker="s",
                   facecolors="none" if small else GREEN, edgecolors=GREEN)
        annotate(name + ("*" if small else ""), xv, yv)
    ax.scatter([], [], s=42, color=GREEN, marker="s",
               label=f"four inversion-split categories (Pearson {r_inv:+.2f})")
    ax.axhline(0.5, color=INK, linewidth=0.8, linestyle=":")
    ax.axvline(1.0, color=INK, linewidth=0.8, linestyle=":")
    ax.set_xlabel("human / synthetic mean word count", fontsize=9)
    ax.set_ylabel("AUROC", fontsize=9)
    ax.set_xlim(0.0, 2.0)
    ax.set_ylim(-0.14, 1.06)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_title("CAP Step 4, read two ways", fontsize=9, color=INK)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)

    fig.tight_layout()
    path = out_dir / "fig_ood_domain_length.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)

    print(f"wrote {path}")
    print("  out-of-domain domains, ported 19 features:")
    for d, ratio, auroc in zip(domains, ood_ratio, ood_auroc):
        print(f"    {pretty[d]:8s} ratio {ratio:.3f}  AUROC {auroc:.4f}  "
              f"shipped {shipped[d]['auroc']:.4f}  RoBERTa {roberta[d]['auroc']:.4f}")
    print(f"    Step 4 Pearson {r_ood:+.4f}, Spearman {spearman(ood_ratio, ood_auroc):+.4f}")
    print("  inversion-split categories, ported 19 features:")
    for name, ratio, auroc in zip(inv_labels, inv_ratio, inv_auroc):
        print(f"    {name:16s} ratio {ratio:.3f}  AUROC {auroc:.4f}")
    print(f"    Step 4 Pearson {r_inv:+.4f}, Spearman {spearman(inv_ratio, inv_auroc):+.4f}")
    print(f"    the same on the fifteen verified features: Pearson {r15:+.4f}")
    print(f"  Step 4 on the shipped out-of-domain scores, for the record: "
          f"{step4['SynDet-Lite, 19 features (OOD)']['step4']['pearson_ratio_vs_auroc']:+.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(PAPER), help="directory to write the PNGs into")
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    length_confound_figure(out_dir)
    print()
    step4_figure(out_dir)


if __name__ == "__main__":
    main()
