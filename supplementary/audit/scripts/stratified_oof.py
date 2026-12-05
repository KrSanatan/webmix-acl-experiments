#!/usr/bin/env python3
"""AUDIT (stratified analysis): SynDet-Lite AUROC stratified
by contamination level and by generator model family, leakage-safe (GroupKFold on
seed id). Uses the released signal files + the paper's exact 19-feature / XGBoost
config. Produces the stratified breakdown."""
import json, collections, numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

S1=["ppl_mean","ppl_variance","ppl_skewness","ppl_kurtosis"]
S2=["lex_ttr","lex_hapax_ratio","lex_yules_k","lex_bigram_entropy"]
S3=["burst_mean_burstiness","burst_vocab_concentration","burst_topic_coherence"]
S4=["syn_depth_mean","syn_depth_var","syn_dep_dist_mean","syn_sent_len_var"]
S5=["sim_compression_ratio","sim_trigram_repetition","sim_para_sim_mean","sim_para_sim_max"]
ALL=S1+S2+S3+S4+S5

def load(p):
    return {json.loads(l)["id"]: json.loads(l) for l in open(p)}
sigs=[load(f"experiments/results/signal{i}_{n}.jsonl") for i,n in
      [(1,"perplexity"),(2,"lexical"),(3,"burstiness"),(4,"syntactic"),(5,"similarity")]]
ids=set(sigs[0])
for s in sigs[1:]: ids&=set(s)
rows=[]
for _id in ids:
    r=dict(sigs[0][_id])
    for s in sigs[1:]: r.update(s[_id])
    rows.append(r)
df=pd.DataFrame(rows)
df["seed"]=df["id"].str.extract(r"(c4_\d+)")[0].fillna(df["id"])
df["y"]=df["is_synthetic"].astype(int)
print(f"joined docs={len(df)}  synth={df.y.sum()}  human={(df.y==0).sum()}")

X=StandardScaler().fit_transform(df[ALL].values); y=df["y"].values; g=df["seed"].values
clf=XGBClassifier(n_estimators=200,max_depth=6,learning_rate=0.1,subsample=0.8,
                  colsample_bytree=0.8,random_state=42,eval_metric="logloss",use_label_encoder=False)
# out-of-fold predictions, GroupKFold by seed (no seed's rewrites split across folds)
oof=np.zeros(len(df))
for tr,te in GroupKFold(n_splits=5).split(X,y,g):
    clf.fit(X[tr],y[tr]); oof[te]=clf.predict_proba(X[te])[:,1]
df["score"]=oof
print(f"OVERALL out-of-fold AUROC = {roc_auc_score(y,oof):.4f}")

def strat_auroc(mask_series, label):
    out={}
    for k in sorted(mask_series.unique(), key=lambda x:(str(type(x)),x)):
        sub=df[mask_series==k]
        # human pool is shared; for per-model, pair each model's synth vs all human
        if label=="model" and k=="human": continue
        if label=="model":
            pool=pd.concat([df[df.y==0], sub])  # all human + this model's synth
            yy=pool["y"].values; ss=pool["score"].values
            nsyn=int(sub.y.sum())
        else:
            yy=sub["y"].values; ss=sub["score"].values
            nsyn=int(sub.y.sum())
        if len(set(yy))<2: 
            out[str(k)]={"auroc":None,"n":len(sub),"n_synth":nsyn,"note":"single-class"}
            continue
        out[str(k)]={"auroc":round(float(roc_auc_score(yy,ss)),4),"n":len(sub),"n_synth":nsyn}
    print(f"\n=== stratified by {label} ===")
    for k,v in out.items(): print(f"  {k}: {v}")
    return out

res={"overall_oof_auroc":round(float(roc_auc_score(y,oof)),4),"n_docs":len(df)}
res["by_contamination"]=strat_auroc(df["contamination_level"],"contamination_level")
res["by_model"]=strat_auroc(df["model"],"model")
json.dump(res,open("experiments/results/stratified_oof.json","w"),indent=2)
print("\nsaved -> experiments/results/stratified_oof.json")
