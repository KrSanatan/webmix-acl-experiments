#!/usr/bin/env python3
"""
Audit analysis: threshold-sensitive metrics per contamination level.

The premise: AUROC is rank-based and largely invariant to test-set
class balance, so evaluating the SAME scorer across contamination splits that
differ mainly in synthetic fraction is close to redundant under AUROC. The
information the contamination axis carries shows up in THRESHOLD-sensitive
metrics (precision/recall/F1), which respond to base rate.

Method (leakage-safe, unlike 04_contamination_curves.py which fits on the full
corpus then scores subsets of it):
  1. 5-fold GroupKFold (group = seed id) -> out-of-fold probabilities for every
     doc. No doc is scored by a model that saw its group.
  2. Fix ONE operating threshold (Youden-J on the pooled OOF ROC).
  3. Slice OOF predictions by contamination_level; report AUROC (to confirm
     the redundancy point) AND precision/recall/F1 at the fixed threshold
     (to show the non-redundant signal).
"""
import os, json, glob, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, roc_curve
from xgboost import XGBClassifier
import warnings; warnings.filterwarnings("ignore")

RESULTS_DIR = "experiments/results"
OUT = os.path.join(RESULTS_DIR, "contamination_threshold")
os.makedirs(OUT, exist_ok=True)

SIGNAL_GROUPS = {
    "s1": ["ppl_mean","ppl_variance","ppl_skewness","ppl_kurtosis"],
    "s2": ["lex_ttr","lex_hapax_ratio","lex_yules_k","lex_bigram_entropy"],
    "s3": ["burst_mean_burstiness","burst_vocab_concentration","burst_topic_coherence"],
    "s4": ["syn_depth_mean","syn_depth_var","syn_dep_dist_mean","syn_sent_len_var"],
    "s5": ["sim_compression_ratio","sim_trigram_repetition","sim_para_sim_mean","sim_para_sim_max"],
}
ALL_FEATURES = [f for feats in SIGNAL_GROUPS.values() for f in feats]

def group_id(doc_id):
    p = doc_id.split("_")
    if doc_id.startswith("syn_") and len(p) >= 3: return f"{p[1]}_{p[2]}"
    if doc_id.startswith("c4_") and len(p) >= 2:  return f"{p[0]}_{p[1]}"
    return doc_id

# ---- load signals ----
signal_data = {}
for sn in ["s1","s2","s3","s4","s5"]:
    m = glob.glob(os.path.join(RESULTS_DIR, f"signal{sn[1]}_*.jsonl"))[0]
    d = {}
    for line in open(m):
        doc = json.loads(line); d[doc["id"]] = doc
    signal_data[sn] = d

common = set(signal_data["s1"])
for sn in ["s2","s3","s4","s5"]: common &= set(signal_data[sn])

rows = []
for did in common:
    r = {"id": did,
         "is_synthetic": int(signal_data["s1"][did]["is_synthetic"]),
         "contamination_level": signal_data["s1"][did].get("contamination_level", None)}
    for sn, feats in SIGNAL_GROUPS.items():
        for f in feats:
            v = signal_data[sn][did].get(f, 0.0)
            r[f] = float(v) if v is not None and not (isinstance(v, float) and np.isnan(v)) else 0.0
    rows.append(r)

df = pd.DataFrame(rows)
df["group_id"] = df["id"].apply(group_id)
print(f"Total docs scored: {len(df)}  (human={int((df.is_synthetic==0).sum())}, "
      f"synth={int((df.is_synthetic==1).sum())}, groups={df.group_id.nunique()})")

X = StandardScaler().fit_transform(df[ALL_FEATURES].values)
y = df["is_synthetic"].values
groups = df["group_id"].values

# ---- leakage-safe OOF probabilities ----
oof = np.full(len(df), np.nan)
for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
    clf = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                        subsample=0.8, colsample_bytree=0.8,
                        eval_metric="logloss", random_state=42, verbosity=0, n_jobs=-1)
    clf.fit(X[tr], y[tr])
    oof[te] = clf.predict_proba(X[te])[:, 1]
df["oof_prob"] = oof

# ---- fix ONE threshold (Youden-J on pooled OOF) ----
fpr, tpr, thr = roc_curve(y, oof)
tau = float(thr[np.argmax(tpr - fpr)])
print(f"Pooled OOF AUROC = {roc_auc_score(y, oof):.4f}   fixed threshold tau = {tau:.4f}")

# ---- per contamination level ----
results = []
print(f"\n{'level':>6} {'n':>5} {'synth%':>7} {'AUROC':>7} {'Prec':>6} {'Rec':>6} {'F1':>6}")
print("-"*52)
for lvl in sorted([l for l in df.contamination_level.dropna().unique() if l > 0]):
    sub = df[df.contamination_level == lvl]
    yb = sub.is_synthetic.values
    pb = sub.oof_prob.values
    if len(set(yb)) < 2:
        continue
    pred = (pb >= tau).astype(int)
    auroc = roc_auc_score(yb, pb)
    prec = precision_score(yb, pred, zero_division=0)
    rec  = recall_score(yb, pred, zero_division=0)
    f1   = f1_score(yb, pred, zero_division=0)
    synp = yb.mean()
    results.append({"level": float(lvl), "n": int(len(sub)), "synth_frac": float(synp),
                    "auroc": float(auroc), "precision": float(prec),
                    "recall": float(rec), "f1": float(f1)})
    print(f"{lvl:>6.2f} {len(sub):>5} {synp*100:>6.1f}% {auroc:>7.3f} {prec:>6.3f} {rec:>6.3f} {f1:>6.3f}")

json.dump({"threshold": tau, "pooled_auroc": float(roc_auc_score(y, oof)),
           "per_level": results}, open(os.path.join(OUT, "contamination_threshold.json"), "w"), indent=2)

# AUROC spread vs precision spread = the quantitative version of the premise
aur = [r["auroc"] for r in results]
prc = [r["precision"] for r in results]
print(f"\nAUROC range across levels     : {max(aur)-min(aur):.3f}  (min {min(aur):.3f}, max {max(aur):.3f})")
print(f"Precision range across levels : {max(prc)-min(prc):.3f}  (min {min(prc):.3f}, max {max(prc):.3f})")
print(f"\nSaved -> {os.path.join(OUT,'contamination_threshold.json')}")
