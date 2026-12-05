"""Exp 3 — How much of each detector's AUROC is length?  (CPU, existing scores, ~1 minute)

Four quantities per detector and setting (in domain, out of domain, reversed-length split):

1. Exact pair decomposition (an identity, not an estimate).
   AUROC is the share of (synthetic, human) pairs ranked correctly. Bin documents by word count.
       AUROC = w_same * AUROC_same_bin + w_diff * AUROC_different_bin
   where w_same is the share of pairs whose two documents fall in the same length bin. AUROC_same_bin
   is the part length cannot explain; AUROC_different_bin is where length can help.

2. Covariate-adjusted AUROC (Janes & Pepe 2009).
   Each synthetic document is ranked only against human documents of similar length. The gap
   AUROC - adjusted AUROC is the length-attributable part of the score.

3. Calibration versus shortcut.
   'Length-sensitive' detectors rank well within each length bin but their score scale drifts with length:
   per-length thresholds fix them. 'Length-exploiting' detectors are weak within bins and get their signal
   from comparing different lengths: per-length thresholds cannot fix them. We report the within-bin AUROC,
   the correlation of the HUMAN-class score with length, and TPR at 1% FPR with one global threshold vs
   per-bin thresholds.

4. The cross-bin win matrix A(b_syn, b_hum) = P(score_syn > score_hum | bins), used by theory_transport.py.
"""
import numpy as np
from scipy.stats import spearmanr

from common import RESULTS, auroc, check_reproduction, load_indomain, load_ood, load_reversed, write_json

N_BINS = 8


def wins(sp, sn):
    """Sum over all (p, n) pairs of 1[sp > sn] + 0.5*1[sp == sn]."""
    sn = np.sort(sn)
    lo = np.searchsorted(sn, sp, side="left")
    hi = np.searchsorted(sn, sp, side="right")
    return float(lo.sum() + 0.5 * (hi - lo).sum())


def bin_edges(length, n_bins=N_BINS):
    edges = np.unique(np.quantile(length, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def analyse(y, s, length, edges):
    ok = ~np.isnan(s)
    y, s, length = y[ok], s[ok], length[ok]
    b = np.digitize(length, edges[1:-1])
    nb = len(edges) - 1
    pos = [s[(y == 1) & (b == k)] for k in range(nb)]
    neg = [s[(y == 0) & (b == k)] for k in range(nb)]
    W = np.zeros((nb, nb))
    N = np.zeros((nb, nb))
    for i in range(nb):
        for j in range(nb):
            if len(pos[i]) and len(neg[j]):
                W[i, j] = wins(pos[i], neg[j])
                N[i, j] = len(pos[i]) * len(neg[j])
    total = N.sum()
    same = np.trace(N)
    res = {"n": int(len(y)), "auroc": auroc(y, s),
           "pairs_same_bin_share": float(same / total) if total else float("nan"),
           "auroc_same_bin": float(np.trace(W) / same) if same else float("nan"),
           "auroc_different_bin": float((W.sum() - np.trace(W)) / (total - same)) if total > same else float("nan")}
    res["identity_check"] = float(res["pairs_same_bin_share"] * res["auroc_same_bin"]
                                  + (1 - res["pairs_same_bin_share"]) * res["auroc_different_bin"])
    # covariate-adjusted AUROC: each synthetic doc placed only among humans of its own bin
    place = []
    for i in range(nb):
        if len(pos[i]) and len(neg[i]):
            sn = np.sort(neg[i])
            lo = np.searchsorted(sn, pos[i], "left")
            hi = np.searchsorted(sn, pos[i], "right")
            place.extend(((lo + 0.5 * (hi - lo)) / len(sn)).tolist())
    res["covariate_adjusted_auroc"] = float(np.mean(place)) if place else float("nan")
    res["share_of_synthetic_with_same_bin_humans"] = float(len(place) / max(1, (y == 1).sum()))
    res["length_attributable_auroc"] = res["auroc"] - res["covariate_adjusted_auroc"]
    # calibration vs shortcut diagnostics
    hm = y == 0
    res["human_score_vs_length_spearman"] = float(spearmanr(s[hm], length[hm]).correlation) if hm.sum() > 2 else float("nan")
    res["synthetic_score_vs_length_spearman"] = float(spearmanr(s[~hm], length[~hm]).correlation) if (~hm).sum() > 2 else float("nan")
    thr = np.quantile(s[hm], 0.99)
    res["tpr_at_1pct_fpr_global_threshold"] = float((s[~hm] > thr).mean())
    hits, n_syn = 0, 0
    fprs = []
    for i in range(nb):
        if len(neg[i]) >= 20 and len(pos[i]):
            t = np.quantile(neg[i], 0.99)
            hits += (pos[i] > t).sum()
            n_syn += len(pos[i])
            fprs.append(float((neg[i] > t).mean()))
    res["tpr_at_1pct_fpr_per_bin_thresholds"] = float(hits / n_syn) if n_syn else float("nan")
    res["per_bin_fpr_under_global_threshold"] = [float((neg[i] > thr).mean()) if len(neg[i]) else None for i in range(nb)]
    res["bins_words"] = [[None if not np.isfinite(edges[k]) else float(edges[k]),
                          None if not np.isfinite(edges[k + 1]) else float(edges[k + 1])] for k in range(nb)]
    res["n_synthetic_per_bin"] = [int(len(p)) for p in pos]
    res["n_human_per_bin"] = [int(len(n)) for n in neg]
    res["win_matrix_syn_bin_by_human_bin"] = np.where(N > 0, W / np.maximum(N, 1), np.nan).round(4).tolist()
    return res


def label(res):
    """Plain-language reading of the diagnostics (a heuristic, stated as such in the output)."""
    a, adj = res["auroc"], res["covariate_adjusted_auroc"]
    if np.isnan(adj):
        return "no same-length human comparisons available"
    if a - adj > 0.05 and adj < a:
        return "length-exploiting: a large part of the AUROC disappears when compared within length"
    if abs(res["human_score_vs_length_spearman"]) > 0.3:
        return "length-sensitive: ranking holds within length, but the human score scale drifts with length"
    return "little length dependence"


def main():
    check_reproduction()
    out = {}
    for setting, loader in [("in_domain", load_indomain), ("out_of_domain", load_ood), ("reversed_split", load_reversed)]:
        d = loader()
        edges = bin_edges(d["length"])
        out[setting] = {}
        for name, s in d["scores"].items():
            r = analyse(d["y"], s, d["length"], edges)
            r["reading"] = label(r)
            out[setting][name] = r
            print(f"[{setting}] {name:45s} AUROC {r['auroc']:.3f}  same-bin {r['auroc_same_bin']:.3f}  "
                  f"adjusted {r['covariate_adjusted_auroc']:.3f}  length-attrib {r['length_attributable_auroc']:+.3f}  "
                  f"human-score~length {r['human_score_vs_length_spearman']:+.2f}")
    write_json(RESULTS / "exp3_length_attribution.json", out)


if __name__ == "__main__":
    main()
