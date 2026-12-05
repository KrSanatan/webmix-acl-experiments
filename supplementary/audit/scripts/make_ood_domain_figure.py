#!/usr/bin/env python3
"""Redraw the original per-domain OOD figure from the historical result files.

The original figure printed DBpedia's RoBERTa AUROC as 0.992 while the OOD table beside it printed
0.991 for the same quantity; the value on the retained per-document scores is 0.99145, so 0.991 is
the correct rounding. This script redraws both panels with every number read from a file in this
tree.

    python audit/scripts/make_ood_domain_figure.py
    python audit/scripts/make_ood_domain_figure.py --out /path/to/overleaf/fig.png

Sources:

  per-domain AUROC       audit/results/ood/bootstrap_ci.json, recomputed by
                         ood_bootstrap_ci.py from the retained per-document scores
  human/synthetic word    historical/results/multigen_ood_results.json, the "SambaNova (original)"
  count ratios            entry, which is the generator subset the OOD table reports

Panel (b) fits a least-squares line through the four SynDet-Lite points and prints Pearson r for
them. Four observations do not support an inferential reading, which is why the panel title says
descriptive; the paper says the same in the CAP protocol box and in the table caption.

Needs matplotlib; see audit/requirements.txt.
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "audit/results/figures/fig_ood_domain_length.png"

DOMAINS = [("ag_news", "AG News"), ("amazon_reviews", "Amazon"),
           ("dbpedia", "DBpedia"), ("imdb", "IMDb")]
SYNDET_COLOR = "#c1461f"
ROBERTA_COLOR = "#2b7bba"


def load(relative):
    path = ROOT / relative
    if not path.is_file():
        raise SystemExit(f"missing input: {relative}")
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def collect():
    ood = load("audit/results/ood/bootstrap_ci.json")["results"]
    multigen = load("historical/results/multigen_ood_results.json")
    original = next(entry for entry in multigen if entry["generator"].startswith("SambaNova"))

    rows = []
    for key, label in DOMAINS:
        rows.append({
            "label": label,
            "ratio": original["domains"][key]["hs_ratio"],
            "syndet": ood["syndet_lite"]["by_domain"][key]["auroc"],
            "roberta": ood["roberta"]["by_domain"][key]["auroc"],
        })
    return rows


def pearson(xs, ys):
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    covariance = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    variance_x = sum((x - mean_x) ** 2 for x in xs)
    variance_y = sum((y - mean_y) ** 2 for y in ys)
    return covariance / (variance_x * variance_y) ** 0.5


def least_squares(xs, ys):
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    slope = (sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
             / sum((x - mean_x) ** 2 for x in xs))
    return slope, mean_y - slope * mean_x


def draw(rows, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ratios = [row["ratio"] for row in rows]
    syndet = [row["syndet"] for row in rows]
    roberta = [row["roberta"] for row in rows]
    correlation = pearson(ratios, syndet)
    slope, intercept = least_squares(ratios, syndet)

    figure, (left, right) = plt.subplots(1, 2, figsize=(14.7, 5.6))

    width = 0.38
    positions = list(range(len(rows)))
    left.bar([p - width / 2 for p in positions], syndet, width, color=SYNDET_COLOR,
             edgecolor="#1a1a1a", linewidth=0.8, label="SynDet-Lite")
    left.bar([p + width / 2 for p in positions], roberta, width, color=ROBERTA_COLOR,
             edgecolor="#1a1a1a", linewidth=0.8, label="RoBERTa")
    for position, value in zip(positions, syndet):
        left.text(position - width / 2, value + 0.008, f"{value:.3f}", ha="center", va="bottom",
                  fontsize=12)
    for position, value in zip(positions, roberta):
        left.text(position + width / 2, value + 0.008, f"{value:.3f}", ha="center", va="bottom",
                  fontsize=12)
    left.axhline(0.5, color="#3a3a5a", linestyle="--", linewidth=1.2)
    left.text(len(rows) - 0.62, 0.508, "chance", ha="right", va="bottom", fontsize=11,
              color="#7a7a8a")
    left.set_xticks(positions)
    left.set_xticklabels([row["label"] for row in rows], fontsize=13)
    left.set_ylim(0.2, 1.045)
    left.set_ylabel("AUROC", fontsize=13)
    left.tick_params(axis="y", labelsize=12)
    left.set_title("(a) Per-domain OOD AUROC", fontsize=14, pad=12)
    left.legend(fontsize=12, loc="lower left", frameon=False)
    left.grid(True, linestyle=":", linewidth=0.7, color="#c8c8c8", alpha=0.7)
    left.set_axisbelow(True)

    line_x = [0.58, 2.02]
    right.plot(line_x, [slope * x + intercept for x in line_x], linestyle="--",
               color=SYNDET_COLOR, linewidth=1.6)
    right.scatter(ratios, syndet, s=110, color=SYNDET_COLOR, edgecolor="#1a1a1a",
                  linewidth=0.8, zorder=3, label="SynDet-Lite")
    right.scatter(ratios, roberta, s=110, color=ROBERTA_COLOR, edgecolor="#1a1a1a",
                  linewidth=0.8, zorder=3, label="RoBERTa")
    for row in rows:
        right.annotate(row["label"], (row["ratio"], row["syndet"]), textcoords="offset points",
                       xytext=(9, -13), fontsize=11, color="#5a6a80")
    right.axhline(0.5, color="#3a3a5a", linestyle="--", linewidth=1.2)
    right.set_xlim(0.55, 2.05)
    right.set_ylim(0.2, 1.045)
    right.set_xlabel("Human / Synthetic length ratio", fontsize=13)
    right.set_ylabel("AUROC", fontsize=13)
    right.tick_params(labelsize=12)
    right.set_title(f"(b) AUROC vs. length ratio  ($r$ = {correlation:.2f}, "
                    f"$n$ = {len(rows)}, descriptive)", fontsize=14, pad=12)
    right.legend(fontsize=12, loc="center right", frameon=False)
    right.grid(True, linestyle=":", linewidth=0.7, color="#c8c8c8", alpha=0.7)
    right.set_axisbelow(True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(out_path, dpi=150)
    plt.close(figure)
    return correlation


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help=f"output PNG (default {DEFAULT_OUT.relative_to(ROOT)})")
    args = parser.parse_args(argv)

    rows = collect()
    for row in rows:
        print(f"{row['label']:8s} ratio={row['ratio']:.2f}  "
              f"SynDet={row['syndet']:.4f}  RoBERTa={row['roberta']:.4f}")
    correlation = draw(rows, args.out)
    print(f"Pearson r (ratio vs SynDet-Lite, n=4) = {correlation:.4f}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
