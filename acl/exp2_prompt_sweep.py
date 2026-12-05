"""Exp 2 — Does the length gap survive other prompts, and how much of it is input truncation?  (needs an LLM)

Exp 0 found that the original pipeline sent only the first 1,500 characters of each source to the model and
capped output at 600 tokens. This experiment separates three causes of the length gap:
  pipeline truncation (input cut to 1,500 chars, output capped), the prompt, and the model's own preference.

Conditions (same sources, same models):
  P0-replica   the original prompt, input cut to text[:1500], output cap 600 tokens  (reproduces the release)
  P0-full      the original prompt, the WHOLE source, no tight output cap
  P1-length    whole source, explicit target: "about N words" (N = source word count)
  P2-structure whole source, keep paragraph structure, plain text, no markdown
  P3-rephrase  whole source, minimal prompt "Rephrase the following text:" (as in Sourati et al. 2026)

Sources: C4 seed documents stratified into four length bins (200-300, 300-450, 450-650, 650-1000 words)
plus short out-of-domain human sources (~125 words), where the release saw little shortening.

Backends:
  --backend ollama   (default) local models through Ollama, e.g. llama3.2:3b qwen2.5:3b gemma2:2b phi3:mini
  --backend openai   any OpenAI-compatible endpoint; key read from the OPENAI_API_KEY environment variable,
                     optional OPENAI_BASE_URL. Never put a key in a file inside this repository.

Output: work/exp2/generations.jsonl (resumable) and results/exp2_prompt_sweep.json with, per model x condition:
  length ratio (source / output) vs full source and vs the text the model saw, log-log slope of output on input,
  word-count AUROC (human source vs rewrite), blank-line rate and AUROC, markdown rate, preamble rate,
  <think>-trace rate.

Examples:
  python acl/exp2_prompt_sweep.py --models llama3.2:3b qwen2.5:3b gemma2:2b phi3:mini --per-bin 30 --short 30
  python acl/exp2_prompt_sweep.py --analyse-only
  OPENAI_API_KEY=... python acl/exp2_prompt_sweep.py --backend openai --models gpt-4o-mini --per-bin 30
"""
import argparse
import json
import os
import re
import time

import numpy as np
import requests

from common import OOD_BENCH, RESULTS, SEED, WORK, auroc, read_jsonl, words, write_json

ORIGINAL = ("Rewrite the following text in your own words, preserving the meaning and approximate length. "
            "Do not add any introduction or explanation — output only the rewritten text.\n\nText to rewrite:\n{text}")
PROMPTS = {
    "P0-replica": ORIGINAL,
    "P0-full": ORIGINAL,
    "P1-length": ("Rewrite the following text in your own words, preserving the meaning. The rewrite must be about "
                  "{n} words long, the same length as the original. Do not add any introduction or explanation "
                  "— output only the rewritten text.\n\nText to rewrite:\n{text}"),
    "P2-structure": ("Rewrite the following text in your own words, preserving the meaning and approximate length. "
                     "Keep the same number of paragraphs, separated exactly as in the original. Use plain text only: "
                     "no markdown, no headings, no bullet points. Output only the rewritten text.\n\nText to rewrite:\n{text}"),
    "P3-rephrase": "Rephrase the following text:\n\n{text}",
}
CAP = {"P0-replica": 600}
DEFAULT_CAP = 2048
BINS = [(200, 300), (300, 450), (450, 650), (650, 1001)]
BLANK = re.compile(r"\n[ \t]*\n")
MD_LINE = re.compile(r"^[ \t]*(#{1,6}[ \t]+|[-*•][ \t]+|\d+[.)][ \t]+)", re.M)
PREAMBLE = re.compile(r"^\s*(here is|here's|sure|certainly|rewritten|rephrased|below is)", re.I)


def sample_sources(per_bin, n_short, seed=0):
    rng = np.random.default_rng(seed)
    seeds = read_jsonl(SEED)
    out = []
    for lo, hi in BINS:
        pool = [s for s in seeds if lo <= words(s["text"]) < hi]
        for k in rng.choice(len(pool), min(per_bin, len(pool)), replace=False):
            out.append({"source_id": pool[k]["id"], "text": pool[k]["text"], "bin": f"{lo}-{hi - 1}"})
    short = [r for r in read_jsonl(OOD_BENCH) if not r["is_synthetic"] and 60 <= words(r["text"]) <= 200]
    for k in rng.choice(len(short), min(n_short, len(short)), replace=False):
        out.append({"source_id": short[k]["id"], "text": short[k]["text"], "bin": "short-ood"})
    return out


def call(backend, model, prompt, cap, timeout=600):
    if backend == "ollama":
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        r = requests.post(f"{host}/api/chat", timeout=timeout, json={
            "model": model, "stream": False, "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 0.7, "num_predict": cap}})
        r.raise_for_status()
        return r.json()["message"]["content"]
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    key = os.environ["OPENAI_API_KEY"]
    r = requests.post(f"{base}/chat/completions", timeout=timeout, headers={"Authorization": f"Bearer {key}"},
                      json={"model": model, "temperature": 0.7, "max_tokens": cap,
                            "messages": [{"role": "user", "content": prompt}]})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def generate(args):
    out = WORK / "exp2" / "generations.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(g["model"], g["condition"], g["source_id"]) for g in read_jsonl(out)} if out.exists() else set()
    sources = sample_sources(args.per_bin, args.short)
    todo = [(m, c, s) for m in args.models for c in args.conditions for s in sources if (m, c, s["source_id"]) not in done]
    print(f"{len(sources)} sources x {len(args.models)} models x {len(args.conditions)} conditions; {len(todo)} calls to make")
    t0 = time.time()
    with open(out, "a", encoding="utf-8") as fh:
        for k, (m, c, s) in enumerate(todo):
            seen = s["text"][:1500] if c == "P0-replica" else s["text"]
            prompt = PROMPTS[c].format(text=seen, n=words(s["text"]))
            try:
                text = call(args.backend, m, prompt, CAP.get(c, DEFAULT_CAP))
            except Exception as e:  # keep going; failed calls are retried on the next run
                print(f"  failed {m} {c} {s['source_id']}: {e}")
                continue
            fh.write(json.dumps({"model": m, "condition": c, "source_id": s["source_id"], "bin": s["bin"],
                                 "source_words": words(s["text"]), "seen_words": words(seen), "output": text}) + "\n")
            fh.flush()
            if (k + 1) % 20 == 0:
                rate = (time.time() - t0) / (k + 1)
                print(f"  {k + 1}/{len(todo)} done, {rate:.1f}s per call, ~{rate * (len(todo) - k - 1) / 3600:.1f} h left", flush=True)


def analyse():
    path = WORK / "exp2" / "generations.jsonl"
    gens = read_jsonl(path)
    src = {}
    for s in read_jsonl(SEED):
        src[s["id"]] = s["text"]
    for r in read_jsonl(OOD_BENCH):
        src.setdefault(r["id"], r["text"])
    res = {}
    for key in sorted({(g["model"], g["condition"]) for g in gens}):
        G = [g for g in gens if (g["model"], g["condition"]) == key]
        out_w = np.array([max(1, words(g["output"])) for g in G], dtype=float)
        src_w = np.array([g["source_words"] for g in G], dtype=float)
        seen_w = np.array([g["seen_words"] for g in G], dtype=float)
        long_ = np.array([g["bin"] != "short-ood" for g in G])
        # human sources vs rewrites as a mini detection benchmark (long sources only)
        hum_txt = [src[g["source_id"]] for g, l in zip(G, long_) if l]
        syn_txt = [g["output"] for g, l in zip(G, long_) if l]
        y = np.array([0] * len(hum_txt) + [1] * len(syn_txt))
        L = np.array([words(t) for t in hum_txt + syn_txt], dtype=float)
        B = np.array([float(bool(BLANK.search(t))) for t in hum_txt + syn_txt])
        beta = float(np.polyfit(np.log(seen_w), np.log(out_w), 1)[0]) if len(G) > 3 else float("nan")
        res[f"{key[0]} | {key[1]}"] = {
            "n": len(G),
            "median_ratio_source_over_output_long": float(np.median(src_w[long_] / out_w[long_])) if long_.any() else None,
            "median_ratio_seen_over_output_long": float(np.median(seen_w[long_] / out_w[long_])) if long_.any() else None,
            "median_ratio_source_over_output_short": float(np.median(src_w[~long_] / out_w[~long_])) if (~long_).any() else None,
            "loglog_slope_output_on_seen_input": beta,
            "wordcount_auroc_long_sources": auroc(y, -L) if len(syn_txt) else None,
            "blank_line_auroc_long_sources": auroc(y, B) if len(syn_txt) else None,
            "share_outputs_with_blank_line": float(np.mean([bool(BLANK.search(g["output"])) for g in G])),
            "share_outputs_with_markdown": float(np.mean([bool(MD_LINE.search(g["output"])) or "**" in g["output"] for g in G])),
            "share_outputs_with_preamble": float(np.mean([bool(PREAMBLE.search(g["output"])) for g in G])),
            "share_outputs_with_think_trace": float(np.mean(["<think>" in g["output"] for g in G])),
        }
        r = res[f"{key[0]} | {key[1]}"]
        print(f"{key[0]:16s} {key[1]:13s} n={r['n']:4d} ratio(long, vs full)={r['median_ratio_source_over_output_long']:.2f} "
              f"ratio(long, vs seen)={r['median_ratio_seen_over_output_long']:.2f} beta={r['loglog_slope_output_on_seen_input']:.2f} "
              f"wordcount AUROC={r['wordcount_auroc_long_sources']:.3f} blank-line AUROC={r['blank_line_auroc_long_sources']:.3f}")
    write_json(RESULTS / "exp2_prompt_sweep.json", res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="ollama", choices=["ollama", "openai"])
    ap.add_argument("--models", nargs="+", default=["llama3.2:3b", "qwen2.5:3b", "gemma2:2b", "phi3:mini"])
    ap.add_argument("--conditions", nargs="+", default=list(PROMPTS))
    ap.add_argument("--per-bin", type=int, default=30, help="C4 sources per length bin (4 bins)")
    ap.add_argument("--short", type=int, default=30, help="short out-of-domain sources")
    ap.add_argument("--analyse-only", action="store_true")
    a = ap.parse_args()
    if not a.analyse_only:
        generate(a)
    analyse()


if __name__ == "__main__":
    main()
