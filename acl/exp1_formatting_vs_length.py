"""Exp 1 — Formatting versus length.  (stage A: CPU seconds; stage B: CPU hours, GPU much faster)

Why: a blank-line indicator alone separates the in-domain classes at AUROC ~0.976 (human C4 documents use
single newlines; rewrites use blank lines between paragraphs). A 2026 preprint (Voznyuk & Grabovoy,
arXiv 2610.13583) shows formatting is the dominant shortcut on other benchmarks. We must separate the two cues.

Stage A (always): surface statistics per document, AUROC of each cue alone, a cross-validated logistic model on
  log length + formatting cues, and a one-sided z-test (Gardner et al. 2021 style) for each binary cue.

Stage B (--rescore): counterfactual re-formatting, then re-scoring with the paper's detectors.
  conditions  original        texts as released
              syn_stripped    synthetic texts: blank lines -> single newline, markdown markers removed
              hum_formatted   human texts: single newlines -> blank lines (makes humans look 'rewritten')
              swapped         both of the above: the formatting cue now points the WRONG way
              placebo         whitespace edit that changes no formatting cue (runs of spaces collapsed)
  detectors   word count, blank-line flag (recomputed; free)
              SynDet-Lite 15 verified features: re-extracted with the released port, scored with fold models
                trained on the RELEASED (unchanged) features, and also retrained on the transformed condition
              Fast-DetectGPT and Binoculars at GPT-2 scale: the released runners, unchanged
  For every condition and detector: AUROC and CAP Step 3 (caliper length-matched AUROC).

Usage:
  python acl/exp1_formatting_vs_length.py                 # stage A only
  python acl/exp1_formatting_vs_length.py --rescore       # stage A + B (resumable)
  python acl/exp1_formatting_vs_length.py --rescore --limit 200   # quick smoke test
  add --device cuda (or mps) to speed up stage B
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

from common import (OOF, RESULTS, SUPP, WORK, auroc, caliper_match, check_reproduction, ensure_repaired_text,
                    oriented, read_jsonl, write_json)

BLANK = re.compile(r"\n[ \t]*\n")
MD_LINE = re.compile(r"^[ \t]*(#{1,6}[ \t]+|[-*•][ \t]+|\d+[.)][ \t]+)", re.M)


def cues(text):
    n_words = max(1, len(text.split()))
    return {"log_words": float(np.log(n_words)),
            "has_blank_line": int(bool(BLANK.search(text))),
            "blank_lines_per_100w": 100 * len(BLANK.findall(text)) / n_words,
            "newlines_per_100w": 100 * text.count("\n") / n_words,
            "markdown_lines_per_100w": 100 * len(MD_LINE.findall(text)) / n_words,
            "bold_markers": int("**" in text),
            "em_dashes_per_1000w": 1000 * text.count("—") / n_words}


def strip_formatting(text):
    t = BLANK.sub("\n", text)
    t = MD_LINE.sub("", t)
    t = t.replace("**", "").replace("__", "")
    return t.strip()


def add_formatting(text):
    return re.sub(r"(?<!\n)\n(?!\n)", "\n\n", text.strip())


def placebo(text):
    return re.sub(r"[ ]{2,}", " ", text)


def transform(cond, text, is_syn):
    if cond == "original":
        return text
    if cond == "placebo":
        return placebo(text)
    if cond == "syn_stripped":
        return strip_formatting(text) if is_syn else text
    if cond == "hum_formatted":
        return text if is_syn else add_formatting(text)
    if cond == "swapped":
        return strip_formatting(text) if is_syn else add_formatting(text)
    raise ValueError(cond)


CONDITIONS = ["original", "placebo", "syn_stripped", "hum_formatted", "swapped"]


def stage_a(rows):
    y = np.array([r["is_synthetic"] for r in rows])
    C = [cues(r["text"]) for r in rows]
    names = list(C[0])
    X = np.array([[c[n] for n in names] for c in C])
    out = {"n": len(rows), "single_cue_auroc": {}, "z_tests_binary_cues": {}}
    for k, n in enumerate(names):
        s = -X[:, k] if n == "log_words" else X[:, k]
        out["single_cue_auroc"][n] = auroc(y, s)
    for n in ("has_blank_line", "bold_markers"):
        k = names.index(n)
        present = X[:, k] == 1
        p0 = y.mean()
        if present.sum():
            phat = y[present].mean()
            z = (phat - p0) / np.sqrt(p0 * (1 - p0) / present.sum())
            out["z_tests_binary_cues"][n] = {"docs_with_cue": int(present.sum()),
                                            "share_synthetic_given_cue": float(phat), "base_rate": float(p0), "z": float(z)}
        out[f"{n}_human_docs_with_cue"] = int(((X[:, k] == 1) & (y == 0)).sum())
        out[f"{n}_synthetic_docs_with_cue"] = int(((X[:, k] == 1) & (y == 1)).sum())
    lr = LogisticRegression(max_iter=2000)
    sets = {"length_only": ["log_words"],
            "formatting_only": ["has_blank_line", "blank_lines_per_100w", "newlines_per_100w", "markdown_lines_per_100w", "bold_markers"],
            "length_plus_formatting": names}
    out["cross_validated_logistic_auroc"] = {}
    for key, cols in sets.items():
        idx = [names.index(c) for c in cols]
        p = cross_val_predict(lr, X[:, idx], y, cv=5, method="predict_proba")[:, 1]
        out["cross_validated_logistic_auroc"][key] = auroc(y, p)
    return out


def write_condition_bench(rows, cond, tag=""):
    """Only documents whose text the condition changes (plus a few unchanged documents so both classes are
    present, which the released runners need to finish); unchanged documents keep their released scores."""
    path = WORK / "exp1" / f"bench_{cond}{tag}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    changed = []
    keep = []
    for r in rows:
        new = transform(cond, r["text"], r["is_synthetic"])
        if new != r["text"]:
            changed.append(r["id"])
            keep.append({"id": r["id"], "text": new, "is_synthetic": r["is_synthetic"]})
    classes = {k["is_synthetic"] for k in keep}
    if keep and len(classes) == 1:
        missing = 1 - classes.pop()
        keep += [{"id": r["id"], "text": r["text"], "is_synthetic": r["is_synthetic"]}
                 for r in rows if r["is_synthetic"] == missing][:5]
    if not path.exists():
        with open(path, "w", encoding="utf-8") as fh:
            for k in keep:
                fh.write(json.dumps(k) + "\n")
    return path, set(changed)


def run_zero_shot(bench, changed, cond, device):
    from common import load_indomain
    base = load_indomain()["scores"]
    ids = load_indomain(with_zero_shot=False)["id"]
    out = {}
    jobs = [("Fast-DetectGPT (GPT-2)", "fast_detectgpt_per_document.py", ["--scoring-model", "gpt2"]),
            ("Binoculars (GPT-2)", "binoculars_per_document.py", ["--observer", "gpt2", "--performer", "gpt2-medium"])]
    for name, script, extra in jobs:
        sc = dict(zip(ids, base[name]))           # released scores for unchanged documents
        if changed:
            stem = WORK / "exp1" / f"{script.split('_')[0]}_{bench.stem}"
            args = [sys.executable, str(SUPP / "experiments/scripts" / script), "--bench", str(bench),
                    "--device", device, "--out", str(stem)] + extra
            if script.startswith("fast"):
                args.append("--resume")
            if not (stem.with_suffix(".json")).exists():
                print(f"running {name} on {len(changed)} changed documents ({cond})", flush=True)
                subprocess.run(args, check=True)
            for r in read_jsonl(stem.with_suffix(".jsonl")):
                if "_meta" not in r and r["id"] in changed:
                    sc[r["id"]] = oriented([r["score"]], r["orientation"])[0]
        out[name] = sc
    return out


def syndet_scores(rows, cond, tag=""):
    """15 verified features re-extracted on the transformed texts; fold models trained on released features."""
    import recompute_syndet_ood as rs
    import syndet_features as sf
    from xgboost import XGBClassifier
    feats, fams = rs.FEATURE_SETS["verified15"]["features"], rs.FEATURE_SETS["verified15"]["families"]
    oof = {r["id"]: r for r in read_jsonl(OOF)}
    ids = [r["id"] for r in rows]
    cache = rs.load_cache_matrix(ids)
    X = np.array([[cache[f][i] for f in feats] for i in ids])
    y = np.array([r["is_synthetic"] for r in rows])
    fold = np.array([oof[i]["fold"] for i in ids])
    feat_file = WORK / "exp1" / f"features_{cond}{tag}.jsonl"
    done = {}
    if feat_file.exists():
        done = {r["id"]: r["features"] for r in read_jsonl(feat_file)}
    Xt = X.copy()
    keep = np.ones(len(ids), bool)
    t0 = time.time()
    with open(feat_file, "a", encoding="utf-8") as fh:
        for k, r in enumerate(rows):
            new = transform(cond, r["text"], r["is_synthetic"])
            if new == r["text"]:
                continue                        # unchanged document keeps its released features
            if r["id"] not in done:
                done[r["id"]] = sf.extract(new, fams)
                fh.write(json.dumps({"id": r["id"], "features": done[r["id"]]}) + "\n")
                fh.flush()
                if len(done) % 250 == 0:
                    print(f"  {cond}: {len(done)} re-extracted, {time.time() - t0:.0f}s", flush=True)
            f = done[r["id"]]
            if f is None:
                keep[k] = False
            else:
                Xt[k] = [f[n] for n in feats]
    s_rel, s_rt = np.zeros(len(ids)), np.zeros(len(ids))
    for fk in sorted(set(fold)):
        te = fold == fk
        m = XGBClassifier(**rs.XGB_PARAMS).fit(X[~te], y[~te])
        s_rel[te] = m.predict_proba(Xt[te])[:, 1]
        tr = (~te) & keep
        m2 = XGBClassifier(**rs.XGB_PARAMS).fit(Xt[tr], y[tr])
        s_rt[te] = m2.predict_proba(Xt[te])[:, 1]
    s_rel[~keep] = np.nan
    s_rt[~keep] = np.nan
    return {"SynDet-Lite 15 (trained on released)": dict(zip(ids, s_rel)),
            "SynDet-Lite 15 (retrained on condition)": dict(zip(ids, s_rt))}


def evaluate(rows, cond, scores):
    ids = [r["id"] for r in rows]
    y = np.array([r["is_synthetic"] for r in rows])
    texts = [transform(cond, r["text"], r["is_synthetic"]) for r in rows]
    L = np.array([len(t.split()) for t in texts], dtype=float)
    all_scores = {"word count": dict(zip(ids, -L)),
                  "blank-line flag": dict(zip(ids, [float(bool(BLANK.search(t))) for t in texts]))}
    all_scores.update(scores)
    matched = caliper_match(ids, y.tolist(), L.tolist())
    out = {}
    for name, sc in all_scores.items():
        s = np.array([sc.get(i, np.nan) for i in ids], dtype=float)
        ok = ~np.isnan(s)
        mm = np.zeros(len(ids), bool)
        mm[matched] = True
        mm &= ok
        out[name] = {"n": int(ok.sum()), "auroc": auroc(y[ok], s[ok]),
                     "cap_step3_matched_auroc": auroc(y[mm], s[mm]), "matched_n": int(mm.sum())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rescore", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="use a random subset of this size (smoke test)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--skip-zero-shot", action="store_true")
    a = ap.parse_args()
    check_reproduction()
    rows = read_jsonl(ensure_repaired_text())
    if a.limit:
        rng = np.random.default_rng(0)
        rows = [rows[i] for i in sorted(rng.choice(len(rows), a.limit, replace=False))]
        WORK.joinpath("exp1").mkdir(exist_ok=True)
    out = {"stage_a_surface_cues": stage_a(rows)}
    sa = out["stage_a_surface_cues"]
    print("single-cue AUROC:", {k: round(v, 3) for k, v in sa["single_cue_auroc"].items()})
    print("cross-validated logistic AUROC:", {k: round(v, 3) for k, v in sa["cross_validated_logistic_auroc"].items()})
    if a.rescore:
        out["stage_b_counterfactuals"] = {}
        tag = f"_limit{a.limit}" if a.limit else ""
        for cond in CONDITIONS:
            scores = {}
            if not a.skip_zero_shot:
                bench, changed = write_condition_bench(rows, cond, tag)
                scores.update(run_zero_shot(bench, changed, cond, a.device))
            scores.update(syndet_scores(rows, cond, tag))
            res = evaluate(rows, cond, scores)
            out["stage_b_counterfactuals"][cond] = res
            print(f"[{cond}]", {k: (round(v['auroc'], 3), round(v['cap_step3_matched_auroc'], 3)) for k, v in res.items()})
    write_json(RESULTS / ("exp1_formatting_vs_length" + (f"_limit{a.limit}" if a.limit else "") + ".json"), out)


if __name__ == "__main__":
    main()
    # On macOS, torch + xgboost (two OpenMP runtimes) can hang at interpreter shutdown after all results are
    # written; exit directly so run_all.sh / run_offline.sh continue.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
