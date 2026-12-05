"""Rebuttal (ICLR 2027 discussion), Appendix AB: truncation intervention.
Usage: python experiments/scripts/truncation_intervention.py <package_root> <out_dir> <in-domain text jsonl with id,text>
Result written by the authors: results/rebuttal/truncation_results.json"""
"""E2: truncate each human document to a word count drawn from the synthetic length distribution,
re-extract the 15 verified features with the released port, score with fold models trained on the
released (untruncated) caches. Synthetic rows keep their cached features."""
import os; os.environ["TOKENIZERS_PARALLELISM"] = "false"
import torch  # must load before xgboost/sklearn, or libomp clashes and GPT-2 init segfaults
import json, sys, time
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score as A
PKG = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PKG / "experiments/scripts"))
import recompute_syndet_ood as rs, syndet_features as sf
from xgboost import XGBClassifier
FEATS = rs.FEATURE_SETS["verified15"]["features"]; FAMS = rs.FEATURE_SETS["verified15"]["families"]
oof = [json.loads(l) for l in open(PKG / "results/verified_indomain/evaluate-cached/oof_predictions.jsonl")]
text = {}
for l in open(sys.argv[3], encoding="utf-8"):
    r = json.loads(l); text[r["id"]] = r["text"]
ids = [r["id"] for r in oof]; y = np.array([r["label"] for r in oof]); fold = np.array([r["fold"] for r in oof])
comp = np.array([r["component"] for r in oof]); L = np.array([r["length"] for r in oof])
cache = rs.load_cache_matrix(ids)
X = np.array([[cache[f][i] for f in FEATS] for i in ids])
rng = np.random.default_rng(0)
syn_len = L[y == 1]
target = {}
for i, lab in zip(ids, y):
    if lab == 0: target[i] = int(rng.choice(syn_len))
feat_file = OUT / "truncated_human_features.jsonl"
done = {}
if feat_file.exists():
    for l in open(feat_file): r = json.loads(l); done[r["id"]] = r
t0 = time.time()
with open(feat_file, "a") as fh:
    for k, i in enumerate(ids):
        if i in done or i not in target: continue
        words = text[i].split()
        tr = " ".join(words[:target[i]])
        f = sf.extract(tr, FAMS)
        rec = {"id": i, "target_words": target[i], "features": f}
        fh.write(json.dumps(rec) + "\n"); fh.flush(); done[i] = rec
        if len(done) % 250 == 0: print(len(done), "humans", round(time.time() - t0), "s", flush=True)
# assemble truncated design matrix
Xt = X.copy(); Lt = L.copy().astype(float); keep = np.ones(len(ids), bool)
for k, i in enumerate(ids):
    if y[k] == 0:
        f = done[i]["features"]
        if f is None: keep[k] = False; continue
        Xt[k] = [f[n] for n in FEATS]; Lt[k] = done[i]["target_words"]
oof_orig = np.zeros(len(ids)); oof_tr = np.zeros(len(ids))
for f_ in sorted(set(fold)):
    te = fold == f_
    m = XGBClassifier(**rs.XGB_PARAMS); m.fit(X[~te], y[~te])
    oof_orig[te] = m.predict_proba(X[te])[:, 1]; oof_tr[te] = m.predict_proba(Xt[te])[:, 1]
def boot(mask, s, B=2000):
    cs = np.unique(comp[mask]); idx = {c: np.flatnonzero(mask & (comp == c)) for c in cs}; r = np.random.default_rng(42); v = []
    for _ in range(B):
        pick = np.concatenate([idx[c] for c in r.choice(cs, len(cs))])
        if len(set(y[pick])) == 2: v.append(A(y[pick], s[pick]))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
res = {
 "n": int(keep.sum()), "humans_declined_after_truncation": int((~keep).sum()),
 "verified15_untruncated_oof": float(A(y[keep], oof_orig[keep])),
 "verified15_truncated": float(A(y[keep], oof_tr[keep])), "verified15_truncated_ci": boot(keep, oof_tr),
 "wordcount_untruncated": float(A(y[keep], -L[keep])),
 "wordcount_truncated": float(A(y[keep], -Lt[keep])), "wordcount_truncated_ci": boot(keep, -Lt),
 "human_mean_words_truncated": float(Lt[(y == 0) & keep].mean()), "synthetic_mean_words": float(L[y == 1].mean()),
 "frac_truncated_scores_gt_0.5_human": float((oof_tr[(y == 0) & keep] > 0.5).mean()),
 "frac_orig_scores_gt_0.5_human": float((oof_orig[(y == 0) & keep] > 0.5).mean()),
}
# retrain-on-truncated arm: model sees truncated humans in training too (removes train/test length shift)
oof_rt = np.zeros(len(ids))
for f_ in sorted(set(fold)):
    te = fold == f_; tr = (~te) & keep
    m = XGBClassifier(**rs.XGB_PARAMS); m.fit(Xt[tr], y[tr]); oof_rt[te] = m.predict_proba(Xt[te])[:, 1]
res["verified15_trained_and_tested_truncated"] = float(A(y[keep], oof_rt[keep])); res["verified15_trained_and_tested_truncated_ci"] = boot(keep, oof_rt)
print(json.dumps(res, indent=1)); (OUT / "e2_results.json").write_text(json.dumps(res, indent=1))
