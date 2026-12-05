"""Exp 5 — Does document length bias corpus-level estimates of AI-text prevalence?  (CPU, ~1 minute)

Corpus audits estimate the SHARE of AI text, not per-document labels. Common estimators:
  CC   classify and count: share of documents above a threshold set at 1% false positives;
  ACC  adjusted count (Rogan-Gladen): (CC - FPR) / (TPR - FPR), with TPR/FPR measured on a calibration set;
  MLE  mixture estimate (in the spirit of Liang et al. 2024): the pi maximising
       sum log(pi*f_syn(s) + (1-pi)*f_hum(s)), with class score densities from the calibration set;
  ACC-L  length-stratified ACC: TPR/FPR per length bin, applied bin by bin, aggregated (the proposed correction).

Data: the six released contamination splits (0%, 5%, 10%, 20%, 40%, 60% synthetic), scored with the
out-of-fold detector scores. Calibration uses in-domain documents NOT in the split being estimated.

Scenarios:
  matched      calibration documents drawn like the target (all lengths);
  long-calib   calibration HUMANS restricted to long documents (>= 500 words), as when a detector is calibrated
               on long-form text and then used on a corpus of mixed length;
  floor-300    the audit drops documents under 300 words before estimating (a common practice); the estimate is
               compared with the true share in the FULL corpus, because that is what the audit claims to measure.
"""
import json

import numpy as np

from common import RESULTS, SPLITS, auroc, check_reproduction, load_indomain, read_jsonl, write_json

BINS = [0, 150, 200, 250, 300, 400, 600, np.inf]


def threshold_rates(s, y, fpr=0.01):
    t = np.quantile(s[y == 0], 1 - fpr)
    return t, float((s[y == 1] > t).mean()), float((s[y == 0] > t).mean())


def mle(s_target, s_cal, y_cal, n_hist=40):
    edges = np.quantile(s_cal, np.linspace(0, 1, n_hist + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    f1 = np.histogram(s_cal[y_cal == 1], edges)[0] + 0.5
    f0 = np.histogram(s_cal[y_cal == 0], edges)[0] + 0.5
    f1, f0 = f1 / f1.sum(), f0 / f0.sum()
    cnt = np.histogram(s_target, edges)[0]
    grid = np.linspace(0, 1, 1001)
    ll = [(cnt * np.log(p * f1 + (1 - p) * f0)).sum() for p in grid]
    return float(grid[int(np.argmax(ll))])


def estimates(s_t, len_t, s_c, y_c, len_c):
    t, tpr, fpr = threshold_rates(s_c, y_c)
    cc = float((s_t > t).mean())
    acc = float(np.clip((cc - fpr) / max(1e-9, tpr - fpr), 0, 1))
    # length-stratified ACC
    bc, bt = np.digitize(len_c, BINS[1:-1]), np.digitize(len_t, BINS[1:-1])
    num = 0.0
    for b in np.unique(bt):
        m_t = bt == b
        m_c = bc == b
        if (y_c[m_c] == 0).sum() >= 20 and (y_c[m_c] == 1).sum() >= 20:
            tb, tprb, fprb = threshold_rates(s_c[m_c], y_c[m_c])
            ccb = (s_t[m_t] > tb).mean()
            num += m_t.sum() * np.clip((ccb - fprb) / max(1e-9, tprb - fprb), 0, 1)
        else:  # no calibration data at this length: fall back to the global rates
            num += m_t.sum() * np.clip(((s_t[m_t] > t).mean() - fpr) / max(1e-9, tpr - fpr), 0, 1)
    return {"CC": cc, "ACC": acc, "MLE": mle(s_t, s_c, y_c), "ACC-L": float(num / len(s_t)),
            "calibration_TPR": tpr, "calibration_FPR": fpr}


def main():
    check_reproduction()
    d = load_indomain()
    pos = {i: k for k, i in enumerate(d["id"])}
    out = {}
    for f in sorted(SPLITS.glob("*.jsonl")):
        split_ids = [r["id"] for r in read_jsonl(f) if r["id"] in pos]
        idx = np.array([pos[i] for i in split_ids])
        in_split = np.zeros(len(d["id"]), bool)
        in_split[idx] = True
        y_t, len_t = d["y"][idx], d["length"][idx]
        true_share = float(y_t.mean())
        res = {"n_scored": int(len(idx)), "true_share": true_share}
        for name, s_all in d["scores"].items():
            ok = ~np.isnan(s_all)
            cal = (~in_split) & ok
            s_t = s_all[idx]
            if np.isnan(s_t).any():
                continue
            r = {}
            r["matched"] = estimates(s_t, len_t, s_all[cal], d["y"][cal], d["length"][cal])
            long_cal = cal & ((d["y"] == 1) | (d["length"] >= 500))
            r["long-calib"] = estimates(s_t, len_t, s_all[long_cal], d["y"][long_cal], d["length"][long_cal])
            keep = len_t >= 300
            if keep.sum() > 10:
                r["floor-300"] = estimates(s_t[keep], len_t[keep], s_all[cal], d["y"][cal], d["length"][cal])
                r["floor-300"]["true_share_in_kept_documents"] = float(y_t[keep].mean())
                r["floor-300"]["share_of_corpus_kept"] = float(keep.mean())
            res[name] = r
        out[f.stem] = res
        line = f"{f.stem:28s} true {true_share:.3f} |"
        for name in ("SynDet-Lite (19 feat.)", "Binoculars (GPT-2)"):
            if name in res:
                m, lc = res[name]["matched"], res[name]["long-calib"]
                line += f" {name.split(' ')[0]}: ACC {m['ACC']:.3f} MLE {m['MLE']:.3f}; long-calib ACC {lc['ACC']:.3f} ACC-L {lc['ACC-L']:.3f};"
        print(line)
    write_json(RESULTS / "exp5_prevalence_bias.json", out)


if __name__ == "__main__":
    main()
