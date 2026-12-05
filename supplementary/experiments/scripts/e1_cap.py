"""Rebuttal (ICLR 2027 discussion), Appendix AC: CAP Steps 1-3 in domain for zero-shot detectors.
Usage: python experiments/scripts/e1_cap.py <package_root> <per-document score jsonl> [<more score jsonl> ...]
Score files used in the paper: results/rebuttal/fastdetectgpt_gpt2_indomain.jsonl, results/rebuttal/binoculars_gpt2_indomain.jsonl"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score as A
PKG = Path(sys.argv[1]); sys.path.insert(0, str(PKG / "experiments/scripts"))
import cap_cross_detector as cc
oof = {json.loads(l)["id"]: json.loads(l) for l in open(PKG / "results/verified_indomain/evaluate-cached/oof_predictions.jsonl")}
out = {}
for path in sys.argv[2:]:
    S = [json.loads(l) for l in open(path) if l.strip()]
    S = [s for s in S if s.get("score") is not None and s["id"] in oof]
    ids = [s["id"] for s in S]; y = np.array([oof[i]["label"] for i in ids])
    sign = -1.0 if S[0].get("orientation") == "lower_is_synthetic" else 1.0
    s = sign * np.array([s_["score"] for s_ in S]); L = np.array([oof[i]["length"] for i in ids], float)
    ens = np.array([oof[i]["scores"]["historical_full19_xgb"] for i in ids]); comp = np.array([oof[i]["component"] for i in ids])
    keep = cc.caliper_match(ids, list(y), list(L)); k = np.array(keep)
    def rres(v):
        r = rankdata(v); X = np.column_stack([np.ones_like(L), np.log(L)]); c, *_ = np.linalg.lstsq(X, r, rcond=None); return A(y, r - X @ c)
    cs = np.unique(comp); idx = {c: np.flatnonzero(comp == c) for c in cs}; rng = np.random.default_rng(42); bs = []; bd = []
    for _ in range(2000):
        p = np.concatenate([idx[c] for c in rng.choice(cs, len(cs))])
        bs.append(A(y[p], s[p])); bd.append(A(y[p], s[p]) - A(y[p], ens[p]))
    out[Path(path).stem] = {
        "n": len(ids), "auroc": A(y, s), "ci": list(np.percentile(bs, [2.5, 97.5])),
        "step1_wordcount_same_rows": A(y, -L), "step2_rank_logwc": rres(s),
        "step3_matched_n": len(keep), "step3_auroc": A(y[k], s[k]), "step3_wordcount": A(y[k], -L[k]),
        "spearman_score_wc": spearmanr(s, L).correlation,
        "ensemble_same_rows": A(y, ens), "ensemble_step3": A(y[k], ens[k]),
        "detector_minus_ensemble": A(y, s) - A(y, ens), "diff_ci": list(np.percentile(bd, [2.5, 97.5])),
    }
print(json.dumps(out, indent=1))
