"""Theory check — a 'length attractor' model of rewriting.  (CPU, seconds)

Model:  L_out = c * L_in^beta  with beta < 1  (log-log linear).
Consequences:
  * long inputs shrink, short inputs grow;
  * a fixed point L* = c^(1/(1-beta)) that rewriting leaves unchanged;
  * after k rounds, L_k = L* * (L_0 / L*)^(beta^k).

Tests on released data:
  1. Fit (c, beta) on generation-1 pairs, where L_in is what the model actually SAW (the pipeline sent only
     the first 1,500 characters; see exp0). Also reported against the full source, for comparison.
  2. Predict mean length at depths 2-5 by iterating the fitted map along each released rewrite chain
     (parent_id links), and compare with the observed means.
  3. Fit the same law on the out-of-domain lineage (short sources, no truncation) and compare beta.
"""
import collections
import re

import numpy as np

from common import MASTER, RESULTS, SUPP, check_reproduction, read_jsonl, words, write_json
from exp0_pipeline_audit import MIN_OVERLAP, build_pool, match_sources


def fit(lin, lout):
    x, y = np.log(lin), np.log(lout)
    beta, a = np.polyfit(x, y, 1)
    c = float(np.exp(a))
    fixed = c ** (1 / (1 - beta)) if beta < 1 else float("inf")
    r = np.corrcoef(x, y)[0, 1]
    return {"n": int(len(x)), "c": c, "beta": float(beta), "fixed_point_words": float(fixed), "r_loglog": float(r)}


def main():
    check_reproduction()
    master = read_jsonl(MASTER)
    by_id = {d["id"]: d for d in master}
    pool = build_pool()
    gen1 = [d for d in master if d["generation"] == 1]
    matched = match_sources(gen1, pool)
    seen_in, full_in, out1 = [], [], []
    for d in gen1:
        if d["id"] in matched and matched[d["id"]][1] >= MIN_OVERLAP and "R1" not in d.get("model", ""):
            src = pool[matched[d["id"]][0]]
            seen_in.append(words(src[:1500]))
            full_in.append(words(src))
            out1.append(words(d["text"]))
    fit_seen = fit(np.array(seen_in), np.array(out1))
    fit_full = fit(np.array(full_in), np.array(out1))
    # depth chains: generation k has parent_id -> generation k-1 document
    observed = collections.defaultdict(list)
    predicted = collections.defaultdict(list)
    pairs_k = []
    for d in master:
        g = d["generation"]
        if g >= 2 and d.get("parent_id") in by_id:
            parent = by_id[d["parent_id"]]
            pairs_k.append((words(parent["text"]), words(d["text"])))
    for d in master:
        if d["generation"] >= 2:
            # walk up to generation 1 to get the chain start
            chain = [d]
            while chain[-1].get("parent_id") in by_id and by_id[chain[-1]["parent_id"]]["generation"] >= 1:
                chain.append(by_id[chain[-1]["parent_id"]])
            start = chain[-1]
            if start["generation"] != 1:
                continue
            k = d["generation"] - 1          # rounds of rewriting after generation 1
            L = words(start["text"])
            for _ in range(k):
                L = fit_seen["c"] * L ** fit_seen["beta"]
            observed[d["generation"]].append(words(d["text"]))
            predicted[d["generation"]].append(L)
    depth = {int(g): {"n": len(observed[g]), "observed_mean_words": float(np.mean(observed[g])),
                      "predicted_mean_words_from_gen1_fit": float(np.mean(predicted[g]))} for g in sorted(observed)}
    fit_chain = fit(np.array([p for p, _ in pairs_k]), np.array([c for _, c in pairs_k])) if pairs_k else None
    lineage = read_jsonl(SUPP / "data/lineage/ood_lineage.jsonl")
    lo = [(r["original_word_count"], r["rewritten_word_count"]) for r in lineage
          if r.get("prompt_type") == "rewrite" and r.get("original_word_count", 0) > 0 and r.get("rewritten_word_count", 0) > 0]
    fit_ood = fit(np.array([a for a, _ in lo]), np.array([b for _, b in lo])) if lo else None
    out = {"gen1_fit_on_text_the_model_saw": fit_seen, "gen1_fit_on_full_source": fit_full,
           "fit_on_depth_2_to_5_parent_child_pairs": fit_chain, "fit_on_ood_lineage_short_sources": fit_ood,
           "depth_prediction": depth}
    print("gen-1 fit on text the model saw:", {k: round(v, 3) for k, v in fit_seen.items()})
    print("gen-1 fit on full source       :", {k: round(v, 3) for k, v in fit_full.items()})
    print("depth 2-5 parent->child fit    :", fit_chain and {k: round(v, 3) for k, v in fit_chain.items()})
    print("OOD lineage (short sources) fit:", fit_ood and {k: round(v, 3) for k, v in fit_ood.items()})
    for g, v in depth.items():
        print(f"depth {g}: observed mean {v['observed_mean_words']:.1f} words, predicted {v['predicted_mean_words_from_gen1_fit']:.1f} (n={v['n']})")
    write_json(RESULTS / "theory_attractor.json", out)


if __name__ == "__main__":
    main()
