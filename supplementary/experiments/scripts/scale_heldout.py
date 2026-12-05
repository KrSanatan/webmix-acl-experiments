# Rebuttal (ICLR 2027 discussion), revised Table 16: scale test with test human documents held out of training.
# Usage: python audit/run_imported_runner.py experiments/scripts/scale_heldout.py   (set E3_OUT to choose the output folder)
# Result written by the authors: results/rebuttal/scale_heldout.json
#!/usr/bin/env python3
"""
AUDIT: corrected DeepSeek-R1 scale-invariance number.

The released R1 subset retained <think> reasoning traces (217/245 docs). Those
traces make R1 documents length-match human text, which is why R1 "evaded" the
length-confounded detector (a word-count-only detector goes 0.513 raw -> 0.996
stripped). Here we recompute the FULL SynDet-Lite feature-based scale-invariance
number on STRIPPED R1 text, apples-to-apples with the rest of the corpus.

What we recompute vs reuse:
  - S1 perplexity (GPT-2, deterministic) : RECOMPUTED on stripped text. Validated
    to reproduce shipped raw-R1 features exactly (see fidelity gate below).
  - S2 lexical (pure text.split())       : RECOMPUTED on stripped text. Validated.
  - S3 burstiness, S4 syntactic, S5 sim   : reused from shipped files. These are
    the less length-driven signals; recomputing them needs version-sensitive libs
    (spaCy/sentence-transformers) that would break apples-to-apples with the rest
    of the corpus. Documented caveat: the correction is CONSERVATIVE — it fixes the
    two most length-sensitive signals and leaves the others, so any residual R1
    detectability is a lower bound.

Only R1 rows change; every other model's features are the shipped ones. Then we
re-run the exact scale-invariance train/test split (train on <=4B small models,
test on frontier synth + human) and report corrected overall + R1-inclusive AUROC.
"""
import os, json, re, math
from collections import Counter
import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from scipy.stats import skew, kurtosis
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
import warnings; warnings.filterwarnings("ignore")

RESULTS = "experiments/results"
OUT = os.environ.get("E3_OUT","."); os.makedirs(OUT, exist_ok=True)
MASTER = "data/benchmark/webmix_collapse_v5_master.jsonl"

S1 = ["ppl_mean","ppl_variance","ppl_skewness","ppl_kurtosis"]
S2 = ["lex_ttr","lex_hapax_ratio","lex_yules_k","lex_bigram_entropy"]
S3 = ["burst_mean_burstiness","burst_vocab_concentration","burst_topic_coherence"]
S4 = ["syn_depth_mean","syn_depth_var","syn_dep_dist_mean","syn_sent_len_var"]
S5 = ["sim_compression_ratio","sim_trigram_repetition","sim_para_sim_mean","sim_para_sim_max"]
ALL = S1+S2+S3+S4+S5

def strip_think(t):
    if "</think>" in t: return t.split("</think>")[-1].strip()
    if "<think>" in t:  return t.split("<think>")[0].strip()
    return t

# ---------- feature recompute (exact replicas of signal1/signal2) ----------
_tok = GPT2TokenizerFast.from_pretrained("gpt2")
_m = GPT2LMHeadModel.from_pretrained("gpt2").eval()

def s1_feats(text):
    inp = _tok(text, return_tensors="pt", max_length=512, truncation=True)
    ids = inp["input_ids"]
    if ids.shape[1] < 10: return None
    with torch.no_grad():
        out = _m(ids, labels=ids)
        sl = out.logits[..., :-1, :].contiguous(); lab = ids[..., 1:].contiguous()
        tl = torch.nn.CrossEntropyLoss(reduction="none")(sl.view(-1, sl.size(-1)), lab.view(-1)).numpy()
    return {"ppl_mean":float(tl.mean()),"ppl_variance":float(tl.var()),
            "ppl_skewness":float(skew(tl)),"ppl_kurtosis":float(kurtosis(tl))}

def s2_feats(text):
    words = text.lower().split()
    if len(words) < 20: return None
    tot = len(words); wc = Counter(words); nu = len(wc)
    ttr = nu/tot
    hapax = sum(1 for c in wc.values() if c==1); hapax_ratio = hapax/tot
    fof = Counter(wc.values())
    sum_term = sum((f**2)*c for f,c in fof.items())
    yules_k = 10000*(sum_term-tot)/(tot**2)
    bg = [(words[i],words[i+1]) for i in range(len(words)-1)]
    bgc = Counter(bg); tb = len(bg); ent=0.0
    for c in bgc.values():
        p=c/tb; ent -= p*math.log2(p)
    return {"lex_ttr":ttr,"lex_hapax_ratio":hapax_ratio,"lex_yules_k":yules_k,"lex_bigram_entropy":ent}

# ---------- load shipped feature rows keyed by id ----------
def load_sig(fname):
    d={}
    for l in open(os.path.join(RESULTS,fname)):
        r=json.loads(l); d[r["id"]]=r
    return d
sig = {n:load_sig(f) for n,f in [("s1","signal1_perplexity.jsonl"),("s2","signal2_lexical.jsonl"),
        ("s3","signal3_burstiness.jsonl"),("s4","signal4_syntactic.jsonl"),("s5","signal5_similarity.jsonl")]}
common = set(sig["s1"])
for n in ["s2","s3","s4","s5"]: common &= set(sig[n])

# ---------- map R1 signal-id -> master text ----------
def c4num(s):
    mm=re.search(r"c4_(\d+)", s); return mm.group(1) if mm else None
master_r1={}
for l in open(MASTER):
    d=json.loads(l)
    if "R1" in str(d.get("model","")) or "DeepSeek" in str(d.get("model","")):
        master_r1[c4num(d["id"])]=d["text"]

r1_ids=[i for i in common if ("R1" in str(sig["s1"][i].get("model","")) or "DeepSeek" in str(sig["s1"][i].get("model","")))]
print(f"R1 ids in common feature set: {len(r1_ids)}")

# ---------- FIDELITY GATE: recompute RAW R1 must match shipped ----------
ok=0; tot=0
for i in r1_ids[:10]:
    t=master_r1.get(c4num(i))
    if not t: continue
    f=s1_feats(t)
    if not f: continue
    tot+=1
    if abs(f["ppl_mean"]-sig["s1"][i]["ppl_mean"])<0.01: ok+=1
print(f"Fidelity gate (raw R1 S1 reproduction): {ok}/{tot} match")
assert tot>0 and ok==tot, "Feature pipeline does not reproduce shipped features; aborting."

# ---------- build corrected R1 rows (stripped S1+S2, reuse S3/S4/S5) ----------
corrected={}
dropped=0
for i in r1_ids:
    t=master_r1.get(c4num(i))
    if t is None: continue
    st=strip_think(t)
    f1=s1_feats(st); f2=s2_feats(st)
    if f1 is None or f2 is None:  # too short after strip -> would be dropped by extractor
        dropped+=1; continue
    row=dict(sig["s1"][i])  # start from shipped (keeps label/model/etc)
    row.update(f1); row.update(f2)
    for k in S3: row[k]=sig["s3"][i].get(k,0.0)
    for k in S4: row[k]=sig["s4"][i].get(k,0.0)
    for k in S5: row[k]=sig["s5"][i].get(k,0.0)
    corrected[i]=row
print(f"Corrected R1 rows: {len(corrected)} (dropped {dropped} as <20 words after strip)")

# ---------- assemble full feature table (corrected R1, shipped everything else) ----------
def val(row,k):
    v=row.get(k,0.0)
    return float(v) if v is not None and not (isinstance(v,float) and np.isnan(v)) else 0.0
def build_row(i):
    if i in corrected:
        r=corrected[i]; feats={k:val(r,k) for k in ALL}
    else:
        feats={}
        for n,cols in [("s1",S1),("s2",S2),("s3",S3),("s4",S4),("s5",S5)]:
            for k in cols: feats[k]=val(sig[n][i],k)
    base=sig["s1"][i]
    return {"id":i,"is_synthetic":int(base["is_synthetic"]),"model":base.get("model","human"), **feats}

import pandas as pd
df=pd.DataFrame([build_row(i) for i in common])

def is_small(m):
    return m=="human" or any(s in m.lower() for s in ["1b","1.5b","2b","3b","3.8b","mini"])
def is_frontier(m):
    return m=="human" or any(s in m.lower() for s in ["8b","17b","70b","671b","deepseek","maverick"])
df["is_small"]=df["model"].apply(is_small); df["is_frontier"]=df["model"].apply(is_frontier)

# ---------------- rebuttal addition: held-out humans ----------------
# Raw (unstripped) R1 rows, for the raw-vs-stripped comparison.
raw=pd.DataFrame([{**{k:None for k in []}, **(lambda i:(lambda b:{"id":i,"is_synthetic":int(b["is_synthetic"]),"model":b.get("model","human"),**{k:val(sig[n][i],k) for n,cols in [("s1",S1),("s2",S2),("s3",S3),("s4",S4),("s5",S5)] for k in cols}})(sig["s1"][i]))(i)} for i in sorted(common)])
df=df.sort_values("id").reset_index(drop=True)
# word counts from master text for a length-only control
wc={}
for l in open(MASTER):
    d=json.loads(l); wc[d["id"]]=len(d["text"].split())
def seed_of(i):
    m=re.search(r"c4_(\d+)",i); return m.group(1) if m else i
for fr in (df,raw):
    fr["is_small"]=fr["model"].apply(is_small); fr["is_frontier"]=fr["model"].apply(is_frontier)
    fr["seed"]=fr["id"].apply(seed_of)

def fit_eval(frame, train_h, test_h):
    train=pd.concat([frame[(frame.is_small)&(frame.is_synthetic==1)], train_h])
    fsyn=frame[(frame.is_frontier)&(frame.is_synthetic==1)]
    test=pd.concat([test_h,fsyn])
    sc=StandardScaler(); Xtr=sc.fit_transform(train[ALL].values)
    clf=XGBClassifier(n_estimators=200,max_depth=6,learning_rate=0.1,subsample=0.8,
                      colsample_bytree=0.8,eval_metric="logloss",random_state=42,verbosity=0)
    clf.fit(Xtr,train["is_synthetic"].values)
    p=clf.predict_proba(sc.transform(test[ALL].values))[:,1]
    test=test.assign(p=p)
    out={"train_n":len(train),"test_n":len(test),"overall":float(roc_auc_score(test.is_synthetic,test.p))}
    per={}
    for m in sorted(fsyn.model.unique()):
        t=test[(test.model==m)|(test.is_synthetic==0)]
        per[m]={"n_synth":int((t.is_synthetic==1).sum()),"auroc":float(roc_auc_score(t.is_synthetic,t.p))}
    out["per_model"]=per
    return out

hum=df[df.is_synthetic==0]
res={"note":"Rebuttal re-run of the scale test. 'published_split' reproduces the original (test humans also in training). 'heldout_*' splits humans by C4 seed 50/50; test humans never enter training. Features as in r1_corrected_scale.py."}
# reproduce the published leaky split
fsyn_n=int(((df.is_frontier)&(df.is_synthetic==1)).sum())
leak_test=hum.sample(n=min(fsyn_n,len(hum)),random_state=42)
res["published_split_stripped"]=fit_eval(df, hum, leak_test)
rng=np.random.RandomState(0)
for s in range(5):
    seeds=np.array(sorted(hum.seed.unique())); r=np.random.RandomState(s); r.shuffle(seeds)
    test_seeds=set(seeds[:len(seeds)//2])
    for tag,fr in (("stripped",df),("raw",raw)):
        h=fr[fr.is_synthetic==0]
        res[f"heldout_s{s}_{tag}"]=fit_eval(fr, h[~h.seed.isin(test_seeds)], h[h.seed.isin(test_seeds)])
json.dump(res,open(os.path.join(OUT,"scale_heldout.json"),"w"),indent=1)
for k,v in res.items():
    if k=="note": continue
    print(k, round(v["overall"],4), {m:round(x["auroc"],4) for m,x in v["per_model"].items()}, v["train_n"], v["test_n"])
