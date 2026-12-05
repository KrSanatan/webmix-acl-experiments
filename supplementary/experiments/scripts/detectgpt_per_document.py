#!/usr/bin/env python3
"""DetectGPT probability curvature, per-document scores kept, resumable.

Three differences from `audit/scripts/detectgpt_configurable_scorer.py`, which this file
copies its scoring functions from without changing them:

1. The per-document curvature z-score is written to a JSONL file as it is computed, not discarded
   after the AUROC. CAP steps 2 and 3 need the per-document values.
2. Each document gets its own seed, derived from the run seed and the document id. The shipped
   script draws masking positions and perturber samples from one stream shared across documents,
   which means a run cannot be resumed without changing every later document's score. Per-document
   seeding makes a document's score depend only on its own text and id, so an interrupted run
   resumes and lands on exactly the values an uninterrupted run would have produced.
3. `--resume` reads the ids already present in the output file and skips them. A run at 100
   perturbations takes hours; a dropped connection or a reboot then costs only the document in
   flight.
4. `--shard k/N` scores every Nth document, so N processes on N accelerators cover the set in
   a fraction of the wall clock. Because the document list is sorted by id and each document is
   seeded from its own id, a shard's scores are bit-identical to the same documents' scores in an
   unsharded run, and `combine_shards.py` checks that the union is exactly the full set.
5. `--dtype` is explicit. The shipped script picks float16 on an accelerator, which is not the
   precision the published values were computed at; these runs pass `--dtype float32` so the only
   difference from the published configuration is the perturbation budget.

Neither this script nor the shipped one reproduces the published 0.660 and 0.653 digit for digit:
those runs fixed no torch seed. The comparison this run supports is the perturbation budget, 25
against the 100 prescribed by Mitchell et al. (2023), with everything else held fixed and both
budgets run over the same seeded document subset.

Writes:
  <out>.jsonl   one line per document: id, score, label, domain, word_count
  <out>.json    summary: configuration, n, AUROC, environment, input digest
"""

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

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
    """Copied from audit/scripts/detectgpt_configurable_scorer.py without modification."""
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
    """Copied verbatim."""
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_tokens).to(device)
    if encoded["input_ids"].shape[1] < 2:
        return None
    output = model(**encoded, labels=encoded["input_ids"])
    return -output.loss.item()


@torch.no_grad()
def perturb(text, tokenizer, model, device, rng, max_tokens):
    """Copied verbatim."""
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
    """Copied verbatim: (original - mean perturbed) / std perturbed, higher means machine."""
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


def document_seed(run_seed, document_id):
    digest = hashlib.sha256(f"{run_seed}:{document_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bench", default="ood_large_benchmark.jsonl")
    parser.add_argument("--scorer", default="gpt2")
    parser.add_argument("--perturber", default="t5-small")
    parser.add_argument("--n-perturb", type=int, default=100, help="Mitchell et al. prescribe 100")
    parser.add_argument("--subset", type=int, default=500, help="0 uses every document with at least 20 words")
    parser.add_argument("--selection", choices=("balanced", "permutation"), default="balanced")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--device", default="auto", help="auto, cpu, or any PyTorch device string such as cuda:2")
    parser.add_argument("--dtype", default="auto", choices=("auto", "float32", "float16"))
    parser.add_argument("--shard", default=None, help="k/N: score only documents whose position in the sorted list is congruent to k modulo N")
    parser.add_argument("--resume", action="store_true", help="skip ids already present in <out>.jsonl")
    parser.add_argument("--out", required=True, help="path without extension")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    jsonl = out.with_suffix(".jsonl")

    device = pick_device(args.device)
    selection_rng = np.random.RandomState(args.seed)
    documents, rule = load_documents(args.bench, args.subset, args.selection, selection_rng)
    documents.sort(key=lambda row: str(row["id"]))
    shard = None
    if args.shard:
        index_text, _, count_text = args.shard.partition("/")
        shard, shard_count = int(index_text), int(count_text)
        if not 0 <= shard < shard_count:
            raise SystemExit(f"--shard {args.shard} is out of range")
        documents = [row for position, row in enumerate(documents) if position % shard_count == shard]

    done = {}
    if args.resume and jsonl.exists():
        for line in jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                done[record["id"]] = record
        print(f"resuming: {len(done)} documents already scored", flush=True)

    print(f"device={device} scorer={args.scorer} perturber={args.perturber} budget={args.n_perturb} "
          f"docs={len(documents)} selection={rule}", flush=True)

    if args.dtype == "auto":
        dtype = torch.float32 if device.split(":")[0] == "cpu" else torch.float16
    else:
        dtype = getattr(torch, args.dtype)
    scorer_tokenizer = AutoTokenizer.from_pretrained(args.scorer)
    scorer_model = AutoModelForCausalLM.from_pretrained(args.scorer, torch_dtype=dtype).to(device).eval()
    perturber_tokenizer = AutoTokenizer.from_pretrained(args.perturber)
    perturber_model = AutoModelForSeq2SeqLM.from_pretrained(args.perturber).to(device).eval()

    kept = list(done.values())
    skipped, started = 0, time.time()
    with jsonl.open("a", encoding="utf-8") as sink:
        for index, document in enumerate(documents, 1):
            if document["id"] in done:
                continue
            seed = document_seed(args.seed, document["id"])
            rng = np.random.RandomState(seed)
            torch.manual_seed(seed)
            try:
                value = curvature_score(document["text"], (scorer_tokenizer, scorer_model),
                                        (perturber_tokenizer, perturber_model), device, rng,
                                        args.n_perturb, args.max_tokens)
            except Exception as error:  # one bad document must not end a multi-hour run
                print(f"  document {document['id']} failed: {error}", flush=True)
                skipped += 1
                continue
            if value is None or not np.isfinite(value):
                skipped += 1
                continue
            record = {
                "id": document["id"],
                "score": float(value),
                "label": int(document["is_synthetic"]),
                "domain": document.get("domain", ""),
                "word_count": len(document["text"].split()),
                "orientation": "higher_is_synthetic",
                "document_seed": seed,
            }
            sink.write(json.dumps(record) + "\n")
            sink.flush()
            os.fsync(sink.fileno())
            kept.append(record)
            if index % 10 == 0:
                rate = (time.time() - started) / max(1, len(kept) - len(done))
                print(f"  {index}/{len(documents)} scored={len(kept)} elapsed={time.time() - started:.0f}s "
                      f"{rate:.1f}s/doc", flush=True)

    labels = np.asarray([r["label"] for r in kept])
    scores = np.asarray([r["score"] for r in kept], dtype=float)
    if labels.size == 0 or labels.min() == labels.max():
        raise SystemExit("scored documents are single-class; AUROC is undefined")
    result = {
        "method": "DetectGPT probability curvature (Mitchell et al. 2023)",
        "metric_source": "verbatim copy of audit/scripts/detectgpt_configurable_scorer.py",
        "scorer": args.scorer,
        "perturber": args.perturber,
        "n_perturb": args.n_perturb,
        "bench": args.bench,
        "bench_sha256": hashlib.sha256(Path(args.bench).read_bytes()).hexdigest(),
        "selection_rule": rule,
        "shard": args.shard,
        "seed": args.seed,
        "per_document_seeding": "sha256(seed:id)[:4], so a resumed run equals an uninterrupted one",
        "device": device,
        "dtype": str(dtype),
        "max_tokens": args.max_tokens,
        "n_docs": int(labels.size),
        "n_synth": int(labels.sum()),
        "n_skipped": skipped,
        "auroc": float(roc_auc_score(labels, scores)),
        "score_orientation": "higher curvature z-score means synthetic",
        "runtime_seconds": round(time.time() - started, 1),
        "per_document_file": jsonl.name,
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "numpy": np.__version__, "platform": platform.platform()},
        "limitations": [
            "The shipped 0.660 and 0.653 fixed no torch seed, so this run confirms an effect and its "
            "magnitude rather than regenerating those two values.",
        ],
    }
    out.with_suffix(".json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"AUROC = {result['auroc']:.4f} on {labels.size} documents ({labels.sum()} synthetic)")
    print(f"saved -> {out.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    raise SystemExit(main())
