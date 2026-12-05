#!/usr/bin/env python3
"""DetectGPT probability-curvature detector with a configurable scorer and budget.

Every DetectGPT number in the paper comes from one configuration: a GPT-2 124M scorer, a
T5-small perturber and 25 perturbations. It produced AUROC 0.660 in-domain on 500 documents
(`historical/results/detectgpt_baseline.json`) and 0.653 on the 500-document out-of-distribution
generator subsample (`historical/results/detectgpt_ood.json`).

Mitchell et al. (2023) prescribe 100 perturbations, and a scorer larger than GPT-2 is the
usual configuration. Neither variant had a completed run when this script was written: the
100-perturbation attempt (`audit/scripts/detectgpt_perturbation_budget.py`) was
started and stopped after model loading, leaving no result. Completed runs at 25 and 100
perturbations, with one score per document, were later produced by
`experiments/scripts/detectgpt_per_document.py`, and those are the values the paper reports.

This runner exists so that either knob can actually be turned: scorer, perturber,
perturbation budget, subset size and selection rule are all flags.

Two limits bound what a run of this script can show:

1. The shipped runs fixed no torch seed and the perturber samples (`do_sample=True`), so
   0.660 and 0.653 are not bit-reproducible even on identical hardware. This script fixes
   `--torch-seed` so its own runs are reproducible, which lets it confirm an effect and its
   rough magnitude but not regenerate those two values digit for digit.
2. Raising one knob at a time answers one question at a time. A larger scorer at budget 25
   speaks to "does scorer scale alone rescue DetectGPT", and only a run at budget 100 with a
   larger scorer speaks to DetectGPT in its full prescribed configuration.

Example, the shipped configuration:

    python audit/scripts/detectgpt_configurable_scorer.py \
        --scorer gpt2 --subset 500 --n-perturb 25 \
        --out results/detectgpt/gpt2_scorer_500.json

Example, prescribed budget at a larger scorer (roughly 20 GB of accelerator memory, and
100 perturbations per document is about four times the shipped cost):

    python audit/scripts/detectgpt_configurable_scorer.py \
        --scorer tiiuae/falcon-7b --subset 500 --n-perturb 100 \
        --out results/detectgpt/falcon7b_scorer_100perturb_500.json
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

MASK_RATE = 0.15
MAX_EXTRA_IDS = 99


def pick_device(requested):
    """The device requested, or CUDA when it is available and nothing was requested, else CPU."""
    if requested != "auto":
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_documents(path, subset, selection, rng):
    """Two selection rules, both retained because the two shipped runs used different ones."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        if "is_synthetic" not in row or not isinstance(row.get("text"), str):
            raise SystemExit(f"{path}: every row needs a text field and an explicit is_synthetic label")
        row["is_synthetic"] = int(bool(row["is_synthetic"]))
    rows = [row for row in rows if len(row["text"].split()) >= 20]
    if not subset or subset >= len(rows):
        return rows, "all_documents_min_20_words"
    if selection == "permutation":
        order = rng.permutation(len(rows))
        return [rows[i] for i in order[:subset]], "seeded_permutation_class_proportions_preserved"
    human = [row for row in rows if not row["is_synthetic"]]
    synthetic = [row for row in rows if row["is_synthetic"]]
    half = subset // 2
    take_human = min(len(human), half)
    take_synthetic = min(len(synthetic), half)
    human_index = rng.choice(len(human), take_human, replace=False)
    synthetic_index = rng.choice(len(synthetic), take_synthetic, replace=False)
    selected = [human[i] for i in human_index] + [synthetic[i] for i in synthetic_index]
    return selected, "seeded_class_balanced_draw"


@torch.no_grad()
def mean_log_likelihood(text, tokenizer, model, device, max_tokens):
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_tokens).to(device)
    if encoded["input_ids"].shape[1] < 2:
        return None
    output = model(**encoded, labels=encoded["input_ids"])
    return -output.loss.item()


@torch.no_grad()
def perturb(text, tokenizer, model, device, rng, max_tokens):
    words = text.split()
    if len(words) < 10:
        return text
    count = max(1, int(len(words) * MASK_RATE))
    positions = sorted(rng.choice(len(words), count, replace=False))[:MAX_EXTRA_IDS]
    masked = list(words)
    for slot, position in enumerate(positions):
        masked[position] = f"<extra_id_{slot}>"
    encoded = tokenizer(" ".join(masked), return_tensors="pt", truncation=True, max_length=max_tokens).to(device)
    generated = model.generate(**encoded, max_new_tokens=100, do_sample=True, temperature=1.0, top_p=0.95)
    decoded = tokenizer.decode(generated[0], skip_special_tokens=False)
    fills = {}
    for chunk in decoded.split("<extra_id_")[1:]:
        if ">" not in chunk:
            continue
        index, remainder = chunk.split(">", 1)
        try:
            fills[int(index.strip())] = remainder.split("<")[0].strip()
        except ValueError:
            continue
    filled = list(words)
    for slot, position in enumerate(positions):
        if fills.get(slot):
            filled[position] = fills[slot]
    return " ".join(filled)


def curvature_score(text, scorer, perturber, device, rng, budget, max_tokens):
    """DetectGPT z-score: (original - mean perturbed) / std perturbed, higher means machine."""
    original = mean_log_likelihood(text, *scorer, device, max_tokens)
    if original is None:
        return None
    perturbed = []
    for _ in range(budget):
        variant = perturb(text, *perturber, device, rng, max_tokens)
        value = mean_log_likelihood(variant, *scorer, device, max_tokens)
        if value is not None:
            perturbed.append(value)
    if len(perturbed) < 2:
        return None
    spread = float(np.std(perturbed))
    gap = original - float(np.mean(perturbed))
    return gap if spread < 1e-8 else gap / spread


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bench", default="data/ood_v2/ood_large_benchmark.jsonl")
    parser.add_argument("--scorer", default="gpt2", help="causal LM whose log-likelihood is the score")
    parser.add_argument("--perturber", default="t5-small", help="span-infilling model")
    parser.add_argument("--n-perturb", type=int, default=25, help="Mitchell et al. prescribe 100")
    parser.add_argument("--subset", type=int, default=500, help="0 uses every document with at least 20 words")
    parser.add_argument("--selection", choices=("balanced", "permutation"), default="balanced",
                        help="balanced matches the shipped DetectGPT runs; permutation matches the Binoculars runs")
    parser.add_argument("--seed", type=int, default=42, help="numpy seed for selection and masking")
    parser.add_argument("--torch-seed", type=int, default=42, help="fixes the perturber sampling")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--out", default="results/detectgpt/detectgpt_run.json")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.torch_seed)
    rng = np.random.RandomState(args.seed)
    device = pick_device(args.device)
    documents, rule = load_documents(args.bench, args.subset, args.selection, rng)
    print(f"device={device} scorer={args.scorer} perturber={args.perturber} "
          f"budget={args.n_perturb} docs={len(documents)} selection={rule}", flush=True)

    dtype = torch.float32 if device == "cpu" else torch.float16
    scorer_tokenizer = AutoTokenizer.from_pretrained(args.scorer)
    scorer_model = AutoModelForCausalLM.from_pretrained(args.scorer, torch_dtype=dtype).to(device).eval()
    perturber_tokenizer = AutoTokenizer.from_pretrained(args.perturber)
    perturber_model = AutoModelForSeq2SeqLM.from_pretrained(args.perturber).to(device).eval()

    scores, labels, skipped, started = [], [], 0, time.time()
    for index, document in enumerate(documents, 1):
        value = curvature_score(document["text"], (scorer_tokenizer, scorer_model),
                                (perturber_tokenizer, perturber_model), device, rng,
                                args.n_perturb, args.max_tokens)
        if value is None or not np.isfinite(value):
            skipped += 1
            continue
        scores.append(float(value))
        labels.append(int(document["is_synthetic"]))
        if index % 25 == 0:
            print(f"  {index}/{len(documents)} scored={len(scores)} "
                  f"elapsed={time.time() - started:.0f}s", flush=True)

    labels = np.asarray(labels)
    if labels.min() == labels.max():
        raise SystemExit("scored documents are single-class; AUROC is undefined")
    auroc = float(roc_auc_score(labels, np.asarray(scores)))
    result = {
        "method": "DetectGPT probability curvature (Mitchell et al. 2023)",
        "scorer": args.scorer, "perturber": args.perturber, "n_perturb": args.n_perturb,
        "bench": args.bench, "bench_sha256": hashlib.sha256(Path(args.bench).read_bytes()).hexdigest(),
        "selection_rule": rule, "seed": args.seed, "torch_seed": args.torch_seed,
        "device": device, "dtype": str(dtype), "max_tokens": args.max_tokens,
        "n_docs": int(labels.size), "n_synth": int(labels.sum()), "n_skipped": skipped,
        "auroc": auroc, "score_orientation": "higher curvature z-score means synthetic",
        "runtime_seconds": round(time.time() - started, 1),
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "numpy": np.__version__, "platform": platform.platform()},
        "limitations": [
            "Perturbation sampling is stochastic; the torch seed here makes this run reproducible but "
            "does not reproduce the shipped 0.660 and 0.653, which were run without a fixed torch seed.",
            "The shipped runs used a GPT-2 scorer and 25 perturbations, below the 100 prescribed by "
            "Mitchell et al. (2023); a run only speaks to the configuration recorded in this file.",
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"AUROC = {auroc:.4f} on {labels.size} documents ({labels.sum()} synthetic)")
    print(f"saved -> {out}")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    raise SystemExit(main())
