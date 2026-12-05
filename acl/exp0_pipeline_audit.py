"""Exp 0 — Audit of how the benchmark's rewrites were produced.  (CPU, ~10-20 minutes)

Two facts found while building these experiments, each checked here on the released data:

A. Input truncation. The original generation scripts (CollapseGuard/scripts/generate_synthetic.py,
   generate_massive_async.py, generate_multigen.py, expand_depth_splits.py) send only text[:1500] — the first
   1,500 characters, roughly 250 words — to the model, and cap the output at 600 tokens. If so, rewrites should
   reuse words found only in the first 1,500 characters of their source and almost never words found only later.

B. Source identity. A rewrite's id (e.g. c4_007650_synthetic) is assumed to name its source document
   (c4_007650). We recover each rewrite's true source by content (the source whose first 1,500 characters
   share the most distinctive words with the rewrite) and report how often the id points elsewhere.

C. Consequence for the paper's folds. Folds group each document with its rewrites by id. With true sources
   recovered, we count rewrites whose true source sits in a different fold, then retrain the 19-feature
   detector (same features, same XGBoost settings) with (i) the released folds and (ii) folds grouped by true
   source, and compare out-of-fold AUROC.
"""
import collections
import json
import re

import numpy as np
from sklearn.model_selection import GroupKFold

from common import MASTER, OOF, RESULTS, SEED, auroc, check_reproduction, read_jsonl, write_json

MIN_OVERLAP = 0.25     # share of the rewrite's distinctive words that must be found in the matched source


def content_words(text, n=5):
    return set(re.findall(r"[a-z]{%d,}" % n, text.lower()))


def build_pool():
    pool = {r["id"]: r["text"] for r in read_jsonl(SEED)}
    for r in read_jsonl(MASTER):
        if r["generation"] == 0:
            pool.setdefault(r["id"], r["text"])
    return pool


def match_sources(rewrites, pool):
    head = {k: content_words(v[:1500]) for k, v in pool.items()}
    inv = collections.defaultdict(set)
    for k, s in head.items():
        for w in s:
            inv[w].add(k)
    out = {}
    for d in rewrites:
        rw = content_words(d["text"])
        cnt = collections.Counter()
        for w in rw:
            if len(inv[w]) < 200:          # skip words common to many documents
                for k in inv[w]:
                    cnt[k] += 1
        if not cnt:
            continue
        k, c = cnt.most_common(1)[0]
        out[d["id"]] = (k, c / max(1, len(rw)))
    return out


def truncation_check(pairs, pool):
    per = collections.defaultdict(lambda: {"head": [], "tail": [], "ratio_full": [], "ratio_first1500": []})
    for d, src in pairs:
        s = pool[src]
        p = per[d.get("model", "?")]
        nw = max(1, len(d["text"].split()))
        p["ratio_full"].append(len(s.split()) / nw)
        p["ratio_first1500"].append(len(s[:1500].split()) / nw)
        if len(s) > 2500:
            h, t = content_words(s[:1500], 4), content_words(s[1500:], 4)
            r = content_words(d["text"], 4)
            hu, tu = h - t, t - h
            if len(hu) >= 10 and len(tu) >= 10:
                p["head"].append(len(hu & r) / len(hu))
                p["tail"].append(len(tu & r) / len(tu))
    table = {}
    for m, p in per.items():
        table[m] = {"n_pairs": len(p["ratio_full"]), "n_with_tail": len(p["tail"]),
                    "head_only_words_reused": float(np.mean(p["head"])) if p["head"] else None,
                    "tail_only_words_reused": float(np.mean(p["tail"])) if p["tail"] else None,
                    "rewrites_reusing_over_20pct_of_tail_words": int(sum(x > 0.2 for x in p["tail"])),
                    "median_length_ratio_vs_full_source": float(np.median(p["ratio_full"])),
                    "median_length_ratio_vs_first_1500_chars": float(np.median(p["ratio_first1500"]))}
    return table


def fold_consequence(true_src):
    import recompute_syndet_ood as rs
    from xgboost import XGBClassifier
    rows = read_jsonl(OOF)
    ids = [r["id"] for r in rows]
    y = np.array([r["label"] for r in rows])
    fold = np.array([r["fold"] for r in rows])
    comp = np.array([r["component"] for r in rows])
    fold_of = dict(zip(ids, fold))
    # how many rewrites sit in a different fold from their true source (when the source is in the 9,462)
    split, both = 0, 0
    for i, lab in zip(ids, y):
        if lab == 1 and i in true_src and true_src[i] in fold_of:
            both += 1
            split += int(fold_of[i] != fold_of[true_src[i]])
    cache = rs.load_cache_matrix(ids)
    feats = rs.FEATURE_SETS["full19"]["features"]
    X = np.array([[cache[f][i] for f in feats] for i in ids])

    def oof(groups_or_folds, released):
        s = np.zeros(len(ids))
        splits = ([(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in sorted(set(fold))] if released
                  else list(GroupKFold(n_splits=5).split(X, y, groups_or_folds)))
        for tr, te in splits:
            m = XGBClassifier(**rs.XGB_PARAMS)
            m.fit(X[tr], y[tr])
            s[te] = m.predict_proba(X[te])[:, 1]
        return s

    true_group = np.array([true_src.get(i, c) if lab == 1 else c for i, lab, c in zip(ids, y, comp)])
    s_rel = oof(None, released=True)
    s_true = oof(true_group, released=False)
    return {"rewrites_with_source_in_indomain_set": both,
            "rewrites_in_a_different_fold_from_their_true_source": split,
            "retrained_auroc_released_folds": auroc(y, s_rel),
            "retrained_auroc_folds_grouped_by_true_source": auroc(y, s_true),
            "published_auroc": 0.987}


def main():
    check_reproduction()
    pool = build_pool()
    master = read_jsonl(MASTER)
    gen1 = [d for d in master if d["generation"] == 1]
    print(f"matching {len(gen1)} generation-1 rewrites to their true sources by content ...")
    matched = match_sources(gen1, pool)
    good = {i: k for i, (k, ov) in matched.items() if ov >= MIN_OVERLAP}
    id_pointed = {}
    for d in gen1:
        m = re.match(r"(c4_\d{6})", d["id"])
        id_pointed[d["id"]] = d.get("seed_id") or (m.group(1) if m else None)
    by_model = collections.defaultdict(lambda: [0, 0, 0])
    for d in gen1:
        mdl = d.get("model", "?")
        by_model[mdl][0] += 1
        if d["id"] in good:
            by_model[mdl][1] += 1
            by_model[mdl][2] += int(good[d["id"]] != id_pointed[d["id"]])
    source_identity = {m: {"rewrites": v[0], "true_source_found": v[1], "id_points_to_a_different_document": v[2]}
                       for m, v in sorted(by_model.items(), key=lambda kv: -kv[1][0])}
    pairs = [(d, good[d["id"]]) for d in gen1 if d["id"] in good]
    trunc = truncation_check(pairs, pool)
    for m, r in sorted(trunc.items(), key=lambda kv: -kv[1]["n_pairs"]):
        print(f"{m:36s} pairs {r['n_pairs']:5d}  head-only reused {r['head_only_words_reused']}  "
              f"tail-only reused {r['tail_only_words_reused']}  ratio full {r['median_length_ratio_vs_full_source']:.2f}"
              f"  ratio first-1500 {r['median_length_ratio_vs_first_1500_chars']:.2f}")
    print("retraining the detector with released folds and with folds grouped by true source ...")
    folds = fold_consequence(good)
    print(json.dumps(folds, indent=1))
    write_json(RESULTS / "exp0_pipeline_audit.json",
               {"min_overlap_for_a_match": MIN_OVERLAP, "source_identity_by_model": source_identity,
                "input_truncation_by_model": trunc, "fold_consequence": folds})


if __name__ == "__main__":
    main()
