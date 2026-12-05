#!/usr/bin/env python3
"""
AUDIT check: DetectGPT is the other detector behind the original "detectors
collapse OOD" reading (0.653 on the OOD set). The shipped OOD run used 25
perturbations; DetectGPT (Mitchell et al. 2023) prescribes 100, so the obvious
objection is under-perturbation. This run isolates that variable: SAME gpt2 scorer,
SAME t5-small perturber, SAME deterministic 42-seeded subset, only N=100.

Unlike Binoculars, DetectGPT's z-score (orig-mean)/std is the correct metric --
there is no formula bug to fix. If AUROC stays ~0.65 at 100 perturbations, the
weakness is the gpt2 SCORER (prescribed config uses a >=6B scorer, GPU-bound),
not the perturbation budget -- an honest limitation, stated as such.
"""
import os, json, argparse, numpy as np, torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast, T5ForConditionalGeneration, T5Tokenizer
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--n_perturb", type=int, default=100)
ap.add_argument("--max_docs", type=int, default=150)
ap.add_argument("--out", default="experiments/results/detectgpt_budget/detectgpt_100pert.json")
args = ap.parse_args()
os.makedirs(os.path.dirname(args.out), exist_ok=True)

OOD="data/ood_v2/ood_large_benchmark.jsonl"; MAX_TOKENS=256; MASK_RATE=0.15; DEV="cpu"
np.random.seed(42)

def lp(text, tok, m):
    enc=tok(text,return_tensors="pt",truncation=True,max_length=MAX_TOKENS)
    with torch.no_grad(): out=m(**enc,labels=enc["input_ids"])
    return -out.loss.item()

def perturb(text,tt,tm):
    w=text.split()
    if len(w)<10: return text
    nm=max(1,int(len(w)*MASK_RATE)); idx=sorted(np.random.choice(len(w),nm,replace=False))
    mk=w.copy(); s=0
    for i in idx:
        mk[i]=f"<extra_id_{s}>"; s+=1
        if s>=99: break
    try:
        ins=tt(" ".join(mk),return_tensors="pt",truncation=True,max_length=512)
        with torch.no_grad(): o=tm.generate(**ins,max_new_tokens=100,do_sample=True,temperature=1.0,top_p=0.95)
        dec=tt.decode(o[0],skip_special_tokens=False); fills={}
        for part in dec.split("<extra_id_")[1:]:
            if ">" in part:
                a,b=part.split(">",1)
                try: fills[int(a.strip())]=b.split("<")[0].strip()
                except: pass
        r=w.copy(); s=0
        for i in idx:
            if s in fills and fills[s]: r[i]=fills[s]
            s+=1
        return " ".join(r)
    except: return text

def score(text,st,sm,tt,tm,n):
    o=lp(text,st,sm); ps=[lp(perturb(text,tt,tm),st,sm) for _ in range(n)]
    mp,sp=np.mean(ps),np.std(ps)
    return (o-mp) if sp<1e-8 else (o-mp)/sp

docs=[json.loads(l) for l in open(OOD)]
for d in docs:
    if "is_synthetic" not in d:
        d["is_synthetic"]=1 if d.get("label") in ("synthetic",1,True) else 0
hum=[d for d in docs if not d["is_synthetic"]]; syn=[d for d in docs if d["is_synthetic"]]
nh=min(len(hum),args.max_docs//2); ns=min(len(syn),args.max_docs//2)
hi=list(np.random.choice(len(hum),nh,replace=False)); si=list(np.random.choice(len(syn),ns,replace=False))
docs=[hum[i] for i in hi]+[syn[i] for i in si]
print(f"docs={len(docs)}  n_perturb={args.n_perturb}")

st=GPT2TokenizerFast.from_pretrained("gpt2"); sm=GPT2LMHeadModel.from_pretrained("gpt2").eval()
tt=T5Tokenizer.from_pretrained("t5-small"); tm=T5ForConditionalGeneration.from_pretrained("t5-small").eval()

sc,lb=[],[]
for k,d in enumerate(docs):
    if len(d["text"].split())<20: continue
    sc.append(score(d["text"],st,sm,tt,tm,args.n_perturb)); lb.append(int(d["is_synthetic"]))
    if (k+1)%25==0: print(f"  {k+1}/{len(docs)}")
sc=np.array(sc); lb=np.array(lb); auroc=float(roc_auc_score(lb,sc))
res={"method":"DetectGPT gpt2+t5-small","n_docs":int(len(lb)),"n_perturb":args.n_perturb,
     "auroc":auroc,"paper_25pert_ood":0.653,
     "note":"Same scorer/perturber/subset as shipped OOD run; only perturbation budget raised 25->100. Tests whether the OOD number is perturbation-limited (movable) or scorer-limited (needs GPU-scale scorer)."}
json.dump(res,open(args.out,"w"),indent=2)
print(f"\nDetectGPT AUROC (N={args.n_perturb}) = {auroc:.4f}   paper(25pert)=0.653")
print(f"Saved -> {args.out}")
