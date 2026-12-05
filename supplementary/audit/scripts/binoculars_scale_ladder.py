#!/usr/bin/env python3
"""
AUDIT EXPERIMENT: Binoculars at the prescribed scale.
=================================================================================
The original Binoculars number (0.378) was produced with a 117M/345M GPT-2
pair, not the Falcon-7B configuration the original Binoculars paper (Hans et al.,
ICML 2024) prescribes. The question this script answers: run at the intended scale
on a representative subset, does the OOD collapse still persist?

This script answers that. Two corrections over src/detection/binoculars_baseline.py:
  1. SCALE: Falcon-7B (observer) + Falcon-7B-instruct (performer), the original pair.
  2. METRIC: the TRUE Binoculars score B = log_ppl / log_cross_ppl (Hans et al.),
     not the crude PPL ratio the shipped script used. Machine text -> LOW B.

Run on the SAME OOD set that produced the 0.378 claim, so it is apples-to-apples:
  data/ood_v2/ood_large_benchmark.jsonl  (1,478 docs)

DEVICE: uses CUDA when it is available, otherwise the CPU.

USAGE (on a GPU host):
  # quick representative subset -- ~10-20 min on one accelerator:
  python experiments/binoculars_falcon.py --subset 500
  # full OOD set, apples-to-apples with the 0.378 number:
  python experiments/binoculars_falcon.py

If Falcon-7B OOM/unavailable, pass --observer EleutherAI/gpt-j-6b (a valid
prescribed-scale alternative), or --observer gpt2-large --performer gpt2-xl
for a ~1.5B intermediate point.
"""
import os, json, argparse, math
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score



def pick_device():
    """CUDA when it is available, else CPU."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_docs(path, subset, seed=42):
    docs = [json.loads(l) for l in open(path)]
    docs = [d for d in docs if len(str(d.get("text", "")).split()) >= 20]
    if subset and subset < len(docs):
        # stratified-ish: shuffle deterministically, keep both classes
        rng = np.random.RandomState(seed)
        idx = rng.permutation(len(docs))
        docs = [docs[i] for i in idx[:subset]]
    return docs


@torch.no_grad()
def token_logprobs(text, tok, model, device, max_len):
    enc = tok(text, return_tensors="pt", truncation=True, max_length=max_len).to(device)
    ids = enc["input_ids"]
    if ids.shape[1] < 2:
        return None, None
    out = model(**enc)
    logits = out.logits[:, :-1, :].float()       # predict token t from <t
    targets = ids[:, 1:]
    logprobs = F.log_softmax(logits, dim=-1)
    tgt_lp = logprobs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # [1, T-1]
    return tgt_lp.squeeze(0), logits.squeeze(0)   # per-token logprob under this model, and logits


@torch.no_grad()
def binoculars_score(text, tok_o, m_o, tok_p, m_p, device, max_len):
    """
    CANONICAL Binoculars (Hans et al. 2024), verified line-by-line against the
    reference implementation ahans30/Binoculars (binoculars/metrics.py + detector.py):

        ppl   = -mean_t  log P_performer(x_t | x_<t)                       # performer NLL on the REAL tokens
        x_ppl = -mean_t  sum_v P_observer(v|x_<t) * log P_performer(v|x_<t) # H(softmax(observer), performer)
        B     = ppl / x_ppl

    Reference: `ppl = perplexity(encodings, performer_logits)` and
    `x_ppl = entropy(observer_logits, performer_logits)` where entropy() does
    CrossEntropyLoss(input=performer_logits, target=softmax(observer_logits)).
    Lower B  ==>  machine-generated (repo thresholds ~0.85-0.90). AUROC uses -B.
    Requires a shared tokenizer (Falcon obs+perf share it). We warn on vocab mismatch.
    """
    enc = tok_o(text, return_tensors="pt", truncation=True, max_length=max_len).to(device)
    ids = enc["input_ids"]
    if ids.shape[1] < 2:
        return None
    logits_o = m_o(**enc).logits[:, :-1, :].float()   # observer
    logits_p = m_p(**enc).logits[:, :-1, :].float()   # performer
    targets = ids[:, 1:]

    logP_p = F.log_softmax(logits_p, dim=-1)           # performer log-probs
    P_o    = F.softmax(logits_o, dim=-1)               # observer probs (soft target)

    # numerator: performer NLL on the actual next tokens
    ppl = -logP_p.gather(-1, targets.unsqueeze(-1)).squeeze(-1).mean().item()
    # denominator: cross-entropy H(softmax(observer), performer)
    x_ppl = -(P_o * logP_p).sum(-1).mean().item()
    if x_ppl <= 1e-8:
        return None
    return ppl / x_ppl


def build(model_name, device):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(model_name)
    dtype = torch.float32 if device == "cpu" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, trust_remote_code=True)
    model = model.to(device).eval()
    return tok, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="data/ood_v2/ood_large_benchmark.jsonl")
    ap.add_argument("--observer", default="tiiuae/falcon-7b")
    ap.add_argument("--performer", default="tiiuae/falcon-7b-instruct")
    ap.add_argument("--subset", type=int, default=0, help="0 = full set")
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--out", default="experiments/results/binoculars_ladder/binoculars_falcon.json")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    device = pick_device()
    print(f"Device: {device}")
    print(f"Observer:  {args.observer}\nPerformer: {args.performer}")

    docs = load_docs(args.bench, args.subset)
    print(f"Scoring {len(docs)} docs from {args.bench}"
          f"  (synth={sum(int(d['is_synthetic']) for d in docs)})")

    tok_o, m_o = build(args.observer, device)
    tok_p, m_p = build(args.performer, device)
    if tok_o.get_vocab() != tok_p.get_vocab():
        print("WARNING: observer/performer tokenizers differ; true Binoculars assumes shared tokenizer.")

    scores, labels = [], []
    for i, d in enumerate(docs):
        try:
            b = binoculars_score(d["text"], tok_o, m_o, tok_p, m_p, device, args.max_len)
            if b is None or not math.isfinite(b):
                continue
            scores.append(b)
            labels.append(int(d["is_synthetic"]))
        except Exception as e:
            continue
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(docs)} ...")

    scores = np.array(scores); labels = np.array(labels)
    # machine -> LOW Binoculars, so synthetic-positive AUROC uses -score
    auroc = roc_auc_score(labels, -scores)
    res = {
        "method": "Binoculars (true metric, Hans et al. 2024)",
        "observer": args.observer, "performer": args.performer,
        "bench": args.bench, "n_docs": int(len(labels)),
        "n_synth": int(labels.sum()), "auroc": float(auroc),
        "gpt2_baseline_from_paper": 0.378,
        "note": "Run at prescribed Falcon-7B scale. Compare directly to the earlier 0.378 (GPT-2 117M/345M) on the SAME OOD set.",
    }
    json.dump(res, open(args.out, "w"), indent=2)
    print("\n" + "=" * 60)
    print(f"Binoculars (Falcon-7B) AUROC on OOD set: {auroc:.4f}")
    print(f"Paper's GPT-2-scale number on same set : 0.378")
    print("=" * 60)
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
