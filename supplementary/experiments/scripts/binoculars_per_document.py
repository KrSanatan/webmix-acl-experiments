#!/usr/bin/env python3
"""Binoculars scored one document at a time, keeping the per-document score.

Why this exists. `audit/scripts/binoculars_scale_ladder.py` computes the per-document
Binoculars value and then discards it, writing only the AUROC. CAP steps 2 and 3 need the
per-document values, so this runner keeps them. The metric is copied verbatim from that script so
the AUROC it reports is comparable with the published ladder (0.7219 for the GPT-2 pair, 0.7872 for
the GPT-2-large and XL pair, 0.8486 for the Falcon-7B pair on the full 1,478-document OOD set).

B = ppl / x_ppl where ppl is the performer's mean negative log-likelihood on the observed tokens and
x_ppl is the cross-entropy between the observer's distribution and the performer's. Machine text
scores low, so AUROC is computed against -B.

Writes:
  <out>.jsonl   one line per scored document: id, score, label, domain, word_count
  <out>.json    summary: models, device, n, AUROC, environment, input digest

Usage:
  python binoculars_per_document.py --observer gpt2 --performer gpt2-medium \
      --bench ood_large_benchmark.jsonl --out results/binoculars_gpt2_pair
"""

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
import torch.nn.functional as F



def pick_device(requested):
    """The device requested, or CUDA when it is available and nothing was requested, else CPU."""
    if requested != "auto":
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def binoculars_score(text, tok_o, m_o, tok_p, m_p, device, max_len):
    """Copied from audit/scripts/binoculars_scale_ladder.py without modification."""
    enc = tok_o(text, return_tensors="pt", truncation=True, max_length=max_len).to(device)
    ids = enc["input_ids"]
    if ids.shape[1] < 2:
        return None
    logits_o = m_o(**enc).logits[:, :-1, :].float()
    logits_p = m_p(**enc).logits[:, :-1, :].float()
    targets = ids[:, 1:]

    logP_p = F.log_softmax(logits_p, dim=-1)
    P_o = F.softmax(logits_o, dim=-1)

    ppl = -logP_p.gather(-1, targets.unsqueeze(-1)).squeeze(-1).mean().item()
    x_ppl = -(P_o * logP_p).sum(-1).mean().item()
    if x_ppl <= 1e-8:
        return None
    return ppl / x_ppl


def build(model_name, device):
    from transformers import AutoTokenizer, AutoModelForCausalLM

    tok = AutoTokenizer.from_pretrained(model_name)
    dtype = torch.float32 if device.split(":")[0] == "cpu" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, trust_remote_code=True)
    return tok, model.to(device).eval()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", default="ood_large_benchmark.jsonl")
    parser.add_argument("--observer", default="gpt2")
    parser.add_argument("--performer", default="gpt2-medium")
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--device", default="auto", help="auto, cpu, or any PyTorch device string such as cuda:1")
    parser.add_argument("--out", required=True, help="path without extension")
    args = parser.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    print(f"device {device}, observer {args.observer}, performer {args.performer}", flush=True)

    rows = [json.loads(line) for line in Path(args.bench).read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"{len(rows)} documents from {args.bench}", flush=True)

    tok_o, m_o = build(args.observer, device)
    tok_p, m_p = build(args.performer, device)
    shared_vocab = tok_o.get_vocab() == tok_p.get_vocab()
    if not shared_vocab:
        print("WARNING: observer and performer tokenizers differ", flush=True)

    started = time.time()
    kept = []
    with out.with_suffix(".jsonl").open("w", encoding="utf-8") as sink:
        for index, row in enumerate(rows, 1):
            try:
                value = binoculars_score(row["text"], tok_o, m_o, tok_p, m_p, device, args.max_len)
            except Exception as error:  # a single document must not kill a multi-hour run
                print(f"  document {row.get('id')} failed: {error}", flush=True)
                continue
            if value is None or not math.isfinite(value):
                continue
            record = {
                "id": row["id"],
                "score": float(value),
                "label": int(row["is_synthetic"]),
                "domain": row.get("domain", ""),
                "word_count": len(row["text"].split()),
                "orientation": "lower_is_synthetic",
            }
            sink.write(json.dumps(record) + "\n")
            sink.flush()
            kept.append(record)
            if index % 100 == 0:
                print(f"  {index}/{len(rows)} scored, {time.time() - started:.0f}s", flush=True)

    labels = np.array([r["label"] for r in kept])
    scores = np.array([r["score"] for r in kept])
    summary = {
        "method": "Binoculars (Hans et al. 2024), ppl over cross-ppl",
        "metric_source": "verbatim copy of audit/scripts/binoculars_scale_ladder.py",
        "observer": args.observer,
        "performer": args.performer,
        "shared_tokenizer": bool(shared_vocab),
        "bench": args.bench,
        "bench_sha256": sha256(args.bench),
        "n_scored": int(labels.size),
        "n_synthetic": int(labels.sum()),
        "auroc_negated_score": float(roc_auc_score(labels, -scores)) if labels.size else None,
        "max_len_tokens": args.max_len,
        "device": device,
        "seconds": round(time.time() - started, 1),
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "per_document_file": out.with_suffix(".jsonl").name,
    }
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("observer", "performer", "n_scored", "auroc_negated_score", "seconds")}, indent=2))


if __name__ == "__main__":
    main()
