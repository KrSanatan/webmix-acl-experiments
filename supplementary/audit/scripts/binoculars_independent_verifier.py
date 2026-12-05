#!/usr/bin/env python3
import os
import json
import argparse
import math
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

torch.manual_seed(0)


def load_docs(path, subset, seed=42):
    docs = [json.loads(line) for line in open(path)]
    docs = [d for d in docs if len(str(d.get("text", "")).split()) >= 20]
    if subset and subset < len(docs):
        rng = np.random.RandomState(seed)
        idx = rng.permutation(len(docs))
        docs = [docs[i] for i in idx[:subset]]
    return docs


@torch.no_grad()
def score_document(text, tokenizer, observer, performer, device, max_len):
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_len).to(device)
    ids = enc["input_ids"]
    if ids.shape[1] < 2:
        return None

    logits_o = observer(**enc).logits[:, :-1, :].float()
    logits_p = performer(**enc).logits[:, :-1, :].float()
    targets = ids[:, 1:]

    log_p_performer = F.log_softmax(logits_p, dim=-1)
    log_p_observer = F.log_softmax(logits_o, dim=-1)
    p_observer = F.softmax(logits_o, dim=-1)

    ppl = -log_p_performer.gather(-1, targets.unsqueeze(-1)).squeeze(-1).mean().item()
    x_ppl = -(p_observer * log_p_performer).sum(-1).mean().item()
    if x_ppl <= 1e-8 or ppl <= 0:
        return None

    b_canonical = ppl / x_ppl
    b_logratio = None
    if ppl > 0 and x_ppl > 0 and abs(math.log(x_ppl)) > 1e-8:
        b_logratio = math.log(ppl) / math.log(x_ppl)

    ppl_observer = -log_p_observer.gather(-1, targets.unsqueeze(-1)).squeeze(-1).mean().item()
    crude = math.exp(ppl) / math.exp(ppl_observer) if ppl_observer < 20 else None

    return b_canonical, b_logratio, crude


def oriented_auroc(labels, scores):
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    auroc = roc_auc_score(labels, scores)
    if auroc >= 0.5:
        return auroc, "+score"
    return roc_auc_score(labels, -scores), "-score"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", default="data/ood_v2/ood_large_benchmark.jsonl")
    parser.add_argument("--subset", type=int, default=500)
    parser.add_argument("--max_len", type=int, default=512)
    parser.add_argument("--observer", default="gpt2")
    parser.add_argument("--performer", default="gpt2-medium")
    parser.add_argument("--out", default="runs/binoculars_canonical_verified.json")
    return parser.parse_args()


def main():
    args = parse_args()
    from transformers import AutoTokenizer, AutoModelForCausalLM

    device = "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.observer)
    tokenizer_performer = AutoTokenizer.from_pretrained(args.performer)
    if tokenizer.get_vocab() != tokenizer_performer.get_vocab():
        raise ValueError("observer and performer must share a tokenizer vocabulary")

    observer = AutoModelForCausalLM.from_pretrained(args.observer).to(device).eval()
    performer = AutoModelForCausalLM.from_pretrained(args.performer).to(device).eval()

    docs = load_docs(args.bench, args.subset)

    labels, canonical_scores, logratio_scores, crude_scores = [], [], [], []
    for doc in docs:
        try:
            result = score_document(doc["text"], tokenizer, observer, performer, device, args.max_len)
        except Exception:
            result = None
        if result is None:
            continue
        b_canonical, b_logratio, crude = result
        labels.append(int(doc["is_synthetic"]))
        canonical_scores.append(b_canonical)
        logratio_scores.append(b_logratio if b_logratio is not None else np.nan)
        crude_scores.append(crude if crude is not None else np.nan)

    labels = np.array(labels)

    def clean_auroc(scores):
        values = np.array(scores, dtype=float)
        mask = np.isfinite(values)
        if mask.sum() < 10:
            return None
        return oriented_auroc(labels[mask], values[mask])

    canonical = clean_auroc(canonical_scores)
    logratio = clean_auroc(logratio_scores)
    crude = clean_auroc(crude_scores)

    result = {
        "bench": args.bench,
        "subset": args.subset,
        "n_kept": int(len(labels)),
        "n_synth": int(labels.sum()),
        "observer": args.observer,
        "performer": args.performer,
        "max_len": args.max_len,
        "auroc_canonical_ppl_over_xppl": None if canonical is None else round(canonical[0], 4),
        "orient_canonical": None if canonical is None else canonical[1],
        "auroc_logratio_variant": None if logratio is None else round(logratio[0], 4),
        "orient_logratio": None if logratio is None else logratio[1],
        "auroc_crude_ppl_ratio": None if crude is None else round(crude[0], 4),
        "orient_crude": None if crude is None else crude[1],
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(result, open(args.out, "w"), indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
