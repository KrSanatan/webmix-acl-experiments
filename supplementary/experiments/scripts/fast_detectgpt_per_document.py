#!/usr/bin/env python3
"""Fast-DetectGPT scored one document at a time, keeping the per-document score.

Fast-DetectGPT (Bao et al., ICLR 2024, arXiv:2310.05130) replaces DetectGPT's perturbation step with a
conditional-probability-curvature statistic that needs one forward pass per model instead of a hundred
rewrites. The paper cites it but never evaluated it, and it is the cheapest way to add a third
zero-shot family to the cross-detector CAP table, so this runner adds it.

The statistic is the authors' analytic form, transcribed from `get_sampling_discrepancy_analytic` in
scripts/fast_detect_gpt.py of https://github.com/baoguangsheng/fast-detect-gpt (MIT licensed):

    lprobs = log_softmax(scoring logits);  probs = softmax(sampling logits)
    mean = sum(probs * lprobs)             over the vocabulary, per position
    var  = sum(probs * lprobs^2) - mean^2  over the vocabulary, per position
    d    = (sum_j lprobs[j, x_j] - sum_j mean[j]) / sqrt(sum_j var[j])

No sampling is involved, so the score is deterministic given the models and the text. Machine text
scores high, so AUROC is computed on the score as it stands.

Two documented differences from the reference script, neither of which touches the statistic:

  1. It scores one document at a time from a JSONL benchmark and writes the per-document value, rather
     than looping over paired original and sampled passages and reporting only the AUROC.
  2. Text is truncated to --max-len scoring-model tokens, the same cap the Binoculars runner in this
     package uses, so the two zero-shot detectors see the same prefix of each document. The reference
     script truncates its datasets in a separate step instead.

Writes <out>.jsonl, one line per document, and <out>.json with the configuration and the AUROC.

  python fast_detectgpt_per_document.py --sampling-model gpt2 --scoring-model gpt2 \
      --bench ood_large_benchmark.jsonl --device cpu --out results/fast_detectgpt_gpt2
"""

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
import torch


def pick_device(requested):
    """The device requested, or CUDA when it is available and nothing was requested, else CPU."""
    if requested != "auto":
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def analytic_discrepancy(logits_sampling, logits_scoring, labels):
    """Transcribed from get_sampling_discrepancy_analytic in the authors' fast_detect_gpt.py."""
    if logits_sampling.size(-1) != logits_scoring.size(-1):
        vocab = min(logits_sampling.size(-1), logits_scoring.size(-1))
        logits_sampling = logits_sampling[:, :, :vocab]
        logits_scoring = logits_scoring[:, :, :vocab]
    labels = labels.unsqueeze(-1) if labels.ndim == logits_scoring.ndim - 1 else labels
    lprobs_scoring = torch.log_softmax(logits_scoring, dim=-1)
    probs_sampling = torch.softmax(logits_sampling, dim=-1)
    log_likelihood = lprobs_scoring.gather(dim=-1, index=labels).squeeze(-1)
    mean_ref = (probs_sampling * lprobs_scoring).sum(dim=-1)
    var_ref = (probs_sampling * torch.square(lprobs_scoring)).sum(dim=-1) - torch.square(mean_ref)
    discrepancy = (log_likelihood.sum(dim=-1) - mean_ref.sum(dim=-1)) / var_ref.sum(dim=-1).sqrt()
    return float(discrepancy.mean())


@torch.no_grad()
def score_document(text, tokenizer, scoring, sampling, device, max_len, same_model):
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_len).to(device)
    if encoded["input_ids"].shape[1] < 2:
        return None
    labels = encoded["input_ids"][:, 1:]
    logits_scoring = scoring(**encoded).logits[:, :-1].float()
    logits_sampling = logits_scoring if same_model else sampling(**encoded).logits[:, :-1].float()
    return analytic_discrepancy(logits_sampling, logits_scoring, labels)


def build(name, device, dtype):
    from transformers import AutoTokenizer, AutoModelForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, low_cpu_mem_usage=True)
    return tokenizer, model.to(device).eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", default="ood_large_benchmark.jsonl")
    parser.add_argument("--scoring-model", default="gpt2")
    parser.add_argument("--sampling-model", default=None,
                        help="defaults to the scoring model, which is the white-box setting")
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto", choices=("auto", "float32", "float16", "bfloat16"))
    parser.add_argument("--shard", default=None, help="k/N over the id-sorted benchmark")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", required=True, help="path without extension")
    args = parser.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    jsonl = out.with_suffix(".jsonl")
    device = pick_device(args.device)
    sampling_name = args.sampling_model or args.scoring_model
    same_model = sampling_name == args.scoring_model

    rows = [json.loads(line) for line in Path(args.bench).read_text(encoding="utf-8").splitlines()
            if line.strip()]
    rows.sort(key=lambda row: str(row["id"]))
    if args.shard:
        index_text, _, count_text = args.shard.partition("/")
        shard, shard_count = int(index_text), int(count_text)
        if not 0 <= shard < shard_count:
            raise SystemExit(f"--shard {args.shard} is out of range")
        rows = [row for position, row in enumerate(rows) if position % shard_count == shard]

    done = {}
    if args.resume and jsonl.exists():
        for line in jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                done[str(record["id"])] = record
        print(f"resuming: {len(done)} documents already scored", flush=True)

    if args.dtype == "auto":
        torch_dtype = torch.float32 if device.split(":")[0] == "cpu" else torch.float16
    else:
        torch_dtype = getattr(torch, args.dtype)
    print(f"scoring {args.scoring_model}, sampling {sampling_name}, {device}, {torch_dtype}", flush=True)

    tokenizer, scoring = build(args.scoring_model, device, torch_dtype)
    sampling = None
    if not same_model:
        sampling_tokenizer, sampling = build(sampling_name, device, torch_dtype)
        if sampling_tokenizer.get_vocab() != tokenizer.get_vocab():
            raise SystemExit("the two models do not share a tokenizer, which the statistic assumes")

    started = time.time()
    kept = list(done.values())
    skipped = 0
    with jsonl.open("a" if done else "w", encoding="utf-8") as sink:
        for position, row in enumerate(rows, 1):
            if str(row["id"]) in done:
                continue
            try:
                value = score_document(row["text"], tokenizer, scoring, sampling, device,
                                       args.max_len, same_model)
            except Exception as error:  # one document must not end a long run
                print(f"  document {row.get('id')} failed: {error}", flush=True)
                skipped += 1
                continue
            if value is None or not math.isfinite(value):
                skipped += 1
                continue
            record = {
                "id": row["id"],
                "score": float(value),
                "label": int(row["is_synthetic"]),
                "domain": row.get("domain", ""),
                "word_count": len(row["text"].split()),
                "orientation": "higher_is_synthetic",
            }
            sink.write(json.dumps(record) + "\n")
            sink.flush()
            os.fsync(sink.fileno())
            kept.append(record)
            if position % 100 == 0:
                elapsed = time.time() - started
                print(f"  {position}/{len(rows)} scored={len(kept)} elapsed={elapsed:.0f}s "
                      f"{elapsed / max(1, position - len(done)):.2f}s/doc", flush=True)

    kept.sort(key=lambda record: str(record["id"]))
    labels = np.asarray([record["label"] for record in kept])
    scores = np.asarray([record["score"] for record in kept], dtype=float)
    words = np.asarray([record["word_count"] for record in kept], dtype=float)
    summary = {
        "method": "Fast-DetectGPT conditional probability curvature, analytic form",
        "metric_source": ("transcribed from get_sampling_discrepancy_analytic in "
                          "scripts/fast_detect_gpt.py of github.com/baoguangsheng/fast-detect-gpt"),
        "reference": "Bao et al., Fast-DetectGPT, ICLR 2024, arXiv:2310.05130",
        "scoring_model": args.scoring_model,
        "sampling_model": sampling_name,
        "white_box_same_model": same_model,
        "bench": args.bench,
        "bench_sha256": hashlib.sha256(Path(args.bench).read_bytes()).hexdigest(),
        "shard": args.shard,
        "max_len_tokens": args.max_len,
        "sampling": "none: the analytic form needs no samples, so the score is deterministic",
        "n_docs": len(kept),
        "n_synth": int(labels.sum()),
        "n_skipped": skipped,
        "auroc": float(roc_auc_score(labels, scores)) if labels.size and 0 < labels.sum() < labels.size else None,
        "score_vs_word_count_pearson": float(np.corrcoef(scores, words)[0, 1]) if labels.size > 2 else None,
        "score_orientation": "higher_is_synthetic",
        "device": device,
        "dtype": str(torch_dtype),
        "runtime_seconds": round(time.time() - started, 1),
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "per_document_file": jsonl.name,
    }
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n",
                                       encoding="utf-8")
    print(json.dumps({key: summary[key] for key in
                      ("scoring_model", "sampling_model", "n_docs", "auroc",
                       "score_vs_word_count_pearson", "runtime_seconds")}, indent=2))


if __name__ == "__main__":
    main()
