"""Rebuttal (ICLR 2027 discussion), Appendix AC: Spearman correlation with word count, overall and within each class.
Usage: python experiments/scripts/e1_withinclass.py <oof_predictions.jsonl> <score jsonl> [<score jsonl> ...]"""
import json,sys,numpy as np
from scipy.stats import spearmanr
oof=sys.argv[1]
E={}
for l in open(oof):
    r=json.loads(l); E[r["id"]]=(r["scores"]["historical_full19_xgb"],r["length"],r["label"])
out={}
for f in sys.argv[2:]:
    R=[json.loads(l) for l in open(f)]
    sg=-1 if R[0]["orientation"]=="lower_is_synthetic" else 1
    s=np.array([sg*r["score"] for r in R]); w=np.array([r["word_count"] for r in R]); y=np.array([r["label"] for r in R])
    d={"all":spearmanr(s,w).correlation}
    for c,n in ((0,"human"),(1,"synthetic")):
        m=y==c; d[n]=spearmanr(s[m],w[m]).correlation
    out[f.split("/")[-1]]=d
ids=[r["id"] for r in R]
s=np.array([E[i][0] for i in ids]); w=np.array([r["word_count"] for r in R]); y=np.array([r["label"] for r in R])
d={"all":spearmanr(s,w).correlation}
for c,n in ((0,"human"),(1,"synthetic")):
    m=y==c; d[n]=spearmanr(s[m],w[m]).correlation
out["ensemble_19"]=d
print(json.dumps(out,indent=1))
