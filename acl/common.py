"""Shared paths, loaders and statistics for the ACL experiments.

Everything is resolved relative to this repository, so the folder can be moved or cloned anywhere.
Detector scores are always oriented so that HIGHER = MORE LIKELY SYNTHETIC before any AUROC is taken.
"""
import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
try:  # macOS: torch must be imported before xgboost/sklearn, or libomp clashes and GPT-2 init segfaults.
    import torch  # noqa: F401
except ImportError:
    pass

import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
SUPP = ROOT / "supplementary"
RESULTS = ROOT / "results"
WORK = ROOT / "work"
RESULTS.mkdir(exist_ok=True)
WORK.mkdir(exist_ok=True)
sys.path.insert(0, str(SUPP / "experiments" / "scripts"))

OOF = SUPP / "results/verified_indomain/evaluate-cached/oof_predictions.jsonl"
MASTER = SUPP / "data/benchmark/webmix_collapse_v5_master.jsonl"
SEED = SUPP / "data/seed/seed_corpus.jsonl"
REV_HUMAN = SUPP / "data/original_generation/original_gen_human.jsonl"
REV_SYN = SUPP / "data/original_generation/original_gen_synthetic.jsonl"
OOD_BENCH = SUPP / "data/ood_v2/ood_large_benchmark.jsonl"
SPLITS = SUPP / "data/controlled_splits"
SCORES = SUPP / "experiments/results/scores"
RAW = SUPP / "experiments/results/raw"
REBUTTAL = SUPP / "results/rebuttal"


# ---------------------------------------------------------------- io
def read_jsonl(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=_default), encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)}")


def _default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def words(text):
    """The paper's word rule: whitespace tokens."""
    return len(text.split())


# ---------------------------------------------------------------- statistics
def oriented(scores, orientation):
    s = np.asarray(scores, dtype=float)
    return -s if orientation == "lower_is_synthetic" else s


def auroc(y, s):
    y = np.asarray(y)
    if len(set(y.tolist())) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def boot_ci(y, s, groups=None, B=1000, seed=42):
    """Percentile 95% interval; resamples groups (connected components) when given, else rows within class."""
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    rng = np.random.default_rng(seed)
    vals = []
    if groups is not None:
        groups = np.asarray(groups)
        ug = np.unique(groups)
        idx = {g: np.flatnonzero(groups == g) for g in ug}
        for _ in range(B):
            pick = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
            if len(set(y[pick].tolist())) == 2:
                vals.append(roc_auc_score(y[pick], s[pick]))
    else:
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        for _ in range(B):
            pick = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
            vals.append(roc_auc_score(y[pick], s[pick]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def caliper_match(ids, labels, lengths):
    """The paper's CAP Step 3 matcher (caliper max(5 words, 5%)), imported unchanged from the release."""
    import cap_cross_detector as cc
    return cc.caliper_match(list(ids), list(labels), list(lengths))


# ---------------------------------------------------------------- data loaders
def ensure_repaired_text():
    """In-domain text with the release's cp1252 repair applied (needed to re-score or re-extract)."""
    out = WORK / "indomain_text.jsonl"
    if out.exists():
        return out
    repaired = SUPP / "derived/text_repair/benchmark/webmix_collapse_v5_train.jsonl"
    if not repaired.exists():
        subprocess.run([sys.executable, "tools/repair_mojibake_text.py"], cwd=SUPP, check=True)
    ids = {r["id"] for r in read_jsonl(OOF)}
    n = 0
    with open(out, "w", encoding="utf-8") as fh:
        for r in read_jsonl(repaired):
            if r["id"] in ids:
                fh.write(json.dumps({"id": r["id"], "text": r["text"],
                                     "is_synthetic": int(bool(r["is_synthetic"]))}) + "\n")
                n += 1
    print(f"built {out.relative_to(ROOT)} with {n} documents")
    return out


def load_indomain(with_zero_shot=True):
    """The 9,462 in-domain documents with out-of-fold scores, as the paper evaluates them."""
    rows = read_jsonl(OOF)
    d = {
        "id": np.array([r["id"] for r in rows]),
        "y": np.array([r["label"] for r in rows]),
        "length": np.array([r["length"] for r in rows], dtype=float),
        "component": np.array([r["component"] for r in rows]),
        "fold": np.array([r["fold"] for r in rows]),
        "scores": {"SynDet-Lite (19 feat.)": np.array([r["scores"]["historical_full19_xgb"] for r in rows]),
                   "word count": -np.array([r["length"] for r in rows], dtype=float)},
    }
    if with_zero_shot:
        for name, fn in [("Fast-DetectGPT (GPT-2)", "fastdetectgpt_gpt2_indomain.jsonl"),
                         ("Binoculars (GPT-2)", "binoculars_gpt2_indomain.jsonl")]:
            p = REBUTTAL / fn
            if not p.exists():
                continue
            sc = {r["id"]: oriented([r["score"]], r["orientation"])[0] for r in read_jsonl(p)}
            d["scores"][name] = np.array([sc.get(i, np.nan) for i in d["id"]])
    return d


def load_reversed():
    """The 787-document reversed-length split (humans are the shorter class)."""
    hum, syn = read_jsonl(REV_HUMAN), read_jsonl(REV_SYN)
    rows = hum + syn
    ids = [r["id"] for r in rows]
    d = {"id": np.array(ids),
         "y": np.array([int(bool(r["is_synthetic"])) for r in rows]),
         "length": np.array([words(r["text"]) for r in rows], dtype=float),
         "category": np.array([r.get("category", "") for r in rows]),
         "text": [r["text"] for r in rows], "scores": {}}
    d["scores"]["word count"] = -d["length"]
    for name, fn in [("Fast-DetectGPT (GPT-2)", "fast_detectgpt_gpt2_cpu_inversion.jsonl"),
                     ("Binoculars (GPT-2)", "binoculars_gpt2_pair_cpu_inversion.jsonl")]:
        sc = {r["id"]: oriented([r["score"]], r["orientation"])[0]
              for r in read_jsonl(RAW / fn) if "_meta" not in r}
        d["scores"][name] = np.array([sc.get(i, np.nan) for i in ids])
    with open(SCORES / "syndet_recomputed_full19_original_gen.csv", encoding="utf-8") as fh:
        sc = {r["id"]: float(r["prob_synthetic"]) for r in csv.DictReader(fh)}
    d["scores"]["SynDet-Lite (19 feat.)"] = np.array([sc.get(i, np.nan) for i in ids])
    return d


def load_ood():
    """The 1,478-document out-of-domain set with every released per-document score."""
    bench = read_jsonl(OOD_BENCH)
    ids = [r["id"] for r in bench]
    d = {"id": np.array(ids),
         "y": np.array([int(bool(r["is_synthetic"])) for r in bench]),
         "length": np.array([words(r["text"]) for r in bench], dtype=float),
         "domain": np.array([r.get("domain", "") for r in bench]), "scores": {}}
    d["scores"]["word count"] = -d["length"]
    for p in sorted(SCORES.glob("*.jsonl")):
        rows = read_jsonl(p)
        meta = rows[0].get("_meta", {}) if rows else {}
        sc = {r["id"]: oriented([r["score"]], meta.get("orientation", r.get("orientation")))[0]
              for r in rows if "_meta" not in r}
        d["scores"][meta.get("detector", p.stem)] = np.array([sc.get(i, np.nan) for i in ids])
    with open(SCORES / "syndet_recomputed_full19_ood.csv", encoding="utf-8") as fh:
        sc = {r["id"]: float(r["prob_synthetic"]) for r in csv.DictReader(fh)}
    d["scores"]["SynDet-Lite (19 feat., recomputed)"] = np.array([sc.get(i, np.nan) for i in ids])
    return d


def subset(d, mask):
    out = {k: (v[mask] if isinstance(v, np.ndarray) else v) for k, v in d.items() if k not in ("scores", "text")}
    out["scores"] = {k: v[mask] for k, v in d["scores"].items()}
    if "text" in d:
        out["text"] = [t for t, m in zip(d["text"], mask) if m]
    return out


def check_reproduction():
    """Every experiment starts here: the headline numbers must come out as published, or we stop."""
    d = load_indomain(with_zero_shot=False)
    wc = auroc(d["y"], d["scores"]["word count"])
    ens = auroc(d["y"], d["scores"]["SynDet-Lite (19 feat.)"])
    print(f"reproduction check: word count {wc:.3f} (paper 0.942), SynDet-Lite {ens:.3f} (paper 0.987)")
    if abs(wc - 0.942) > 0.0015 or abs(ens - 0.987) > 0.0015:
        raise SystemExit("REPRODUCTION CHECK FAILED: data or environment differ from the paper's; stopping.")
    return True
