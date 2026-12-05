"""Theory check — can a detector's AUROC under a length shift be PREDICTED from in-domain data?  (CPU, minutes)

Transport identity. Suppose only document length changes between a source set (in domain) and a target set
(the reversed-length split): at any fixed pair of lengths, synthetic-vs-human score comparisons behave the same.
Then, with A(l_syn, l_hum) = P(score_syn > score_hum | lengths),

    AUROC_target = sum_{l, l'} P_target(syn length = l) * P_target(human length = l') * A_source(l, l').

Two estimators are reported for each detector:

  (a) nonparametric: A estimated cell by cell on a fixed word-count grid. Cells the source never observed are
      unknown, so the prediction is an INTERVAL [lower, upper] (unknown cells set to 0 or 1), plus a point value
      that uses observed cells only. 'coverage' is the share of target pair mass with source support.
  (b) length-difference model: P(score_syn > score_hum) = sigmoid(a + b * (log l_syn - log l_hum)), fitted by
      logistic regression on random source pairs. This extrapolates beyond the source's lengths by assumption,
      so it is labelled model-based.

The prediction is compared with the observed target AUROC. A close match means the length shift alone explains
the target behaviour; a large gap measures how much the target differs in something other than length
(here: the reversed split is written from scratch, in other domains, not rewritten).
"""
import numpy as np
from sklearn.linear_model import LogisticRegression

from common import RESULTS, auroc, check_reproduction, load_indomain, load_ood, load_reversed, write_json

GRID = [0, 75, 100, 125, 150, 175, 200, 250, 300, 400, 500, 700, 1000, np.inf]
MIN_CELL = 5          # documents per side for a source cell to count as observed
N_PAIRS = 200_000     # random pairs for the length-difference model


def cell_wins(sp, sn):
    sn = np.sort(sn)
    lo = np.searchsorted(sn, sp, "left")
    hi = np.searchsorted(sn, sp, "right")
    return float(lo.sum() + 0.5 * (hi - lo).sum()) / (len(sp) * len(sn))


def nonparametric(src, tgt, name):
    ys, ss, ls = src["y"], src["scores"][name], src["length"]
    yt, lt = tgt["y"], tgt["length"]
    ok = ~np.isnan(ss)
    ys, ss, ls = ys[ok], ss[ok], ls[ok]
    bs, bt = np.digitize(ls, GRID[1:-1]), np.digitize(lt, GRID[1:-1])
    nb = len(GRID) - 1
    wp = np.bincount(bt[yt == 1], minlength=nb) / (yt == 1).sum()
    wn = np.bincount(bt[yt == 0], minlength=nb) / (yt == 0).sum()
    point_num = point_den = lower = upper = 0.0
    for i in range(nb):
        for j in range(nb):
            w = wp[i] * wn[j]
            if w == 0:
                continue
            sp, sn = ss[(ys == 1) & (bs == i)], ss[(ys == 0) & (bs == j)]
            if len(sp) >= MIN_CELL and len(sn) >= MIN_CELL:
                a = cell_wins(sp, sn)
                point_num += w * a
                point_den += w
                lower += w * a
                upper += w * a
            else:
                upper += w
    return {"coverage": point_den, "point_on_observed_cells": point_num / point_den if point_den else float("nan"),
            "lower_bound": lower, "upper_bound": upper}


def length_difference_model(src, tgt, name, seed=0):
    rng = np.random.default_rng(seed)
    ys, ss, ls = src["y"], src["scores"][name], src["length"]
    ok = ~np.isnan(ss)
    ys, ss, ls = ys[ok], ss[ok], ls[ok]
    P, Nn = np.flatnonzero(ys == 1), np.flatnonzero(ys == 0)
    i, j = rng.choice(P, N_PAIRS), rng.choice(Nn, N_PAIRS)
    x = (np.log(ls[i]) - np.log(ls[j])).reshape(-1, 1)
    win = (ss[i] > ss[j]).astype(int)
    keep = ss[i] != ss[j]
    m = LogisticRegression(C=1e6, max_iter=1000).fit(x[keep], win[keep])
    yt, lt = tgt["y"], tgt["length"]
    Pt, Nt = np.flatnonzero(yt == 1), np.flatnonzero(yt == 0)
    it, jt = rng.choice(Pt, N_PAIRS), rng.choice(Nt, N_PAIRS)
    xt = (np.log(lt[it]) - np.log(lt[jt])).reshape(-1, 1)
    return {"intercept_a": float(m.intercept_[0]), "slope_b_per_log_length_gap": float(m.coef_[0][0]),
            "predicted_target_auroc": float(m.predict_proba(xt)[:, 1].mean()),
            "source_range_log_gap": [float(x.min()), float(x.max())],
            "target_range_log_gap": [float(xt.min()), float(xt.max())]}


def main():
    check_reproduction()
    src = load_indomain()
    out = {"grid_words": [g if np.isfinite(g) else None for g in GRID], "targets": {}}
    for tname, tgt in [("reversed_split", load_reversed()), ("out_of_domain", load_ood())]:
        out["targets"][tname] = {}
        for name in src["scores"]:
            if name not in tgt["scores"]:
                continue
            obs = tgt["scores"][name]
            okt = ~np.isnan(obs)
            t = {k: (v[okt] if isinstance(v, np.ndarray) else v) for k, v in tgt.items() if k != "scores" and k != "text"}
            r = {"observed_target_auroc": auroc(tgt["y"][okt], obs[okt]),
                 "source_auroc": auroc(src["y"][~np.isnan(src["scores"][name])], src["scores"][name][~np.isnan(src["scores"][name])]),
                 "nonparametric": nonparametric(src, t, name),
                 "length_difference_model": length_difference_model(src, t, name)}
            out["targets"][tname][name] = r
            npar, ldm = r["nonparametric"], r["length_difference_model"]
            print(f"[{tname}] {name:26s} observed {r['observed_target_auroc']:.3f} | nonparametric "
                  f"[{npar['lower_bound']:.3f}, {npar['upper_bound']:.3f}] coverage {npar['coverage']:.2f} | "
                  f"length-difference model {ldm['predicted_target_auroc']:.3f}")
    write_json(RESULTS / "theory_transport.json", out)


if __name__ == "__main__":
    main()
