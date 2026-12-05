"""Exp 4 — More detectors through CAP, to answer 'only your own detector fails'.  (CPU ~2 h; GPU minutes)

Detectors added:
  RADAR (TrustSafeAI/RADAR-Vicuna-7B): a public TRAINED detector (RoBERTa-large classifier, adversarially trained
    against a paraphraser). Probability of AI text = softmax(logits)[:, 0], following RADAR's official demo code.
    The script prints the in-domain AUROC under that convention; if it is below 0.5, check the convention
    before using the numbers. RADAR is released for NON-COMMERCIAL use only.
  GPT-2 statistics (DetectLLM family, Su et al. 2023): mean log-likelihood, mean log-rank, and the
    log-likelihood / log-rank ratio (LRR). Cheap zero-shot baselines on the same scorer as the paper's GPT-2 runs.

Datasets: the reversed-length split (787), out of domain (1,478), in domain (9,462; --indomain-limit to subsample).

For each detector and dataset: AUROC, word count on the same rows (CAP Step 1), caliper length-matched AUROC
(CAP Step 3), Spearman correlation of score with length, and the reversed split (CAP Step 5).
Per-document scores are written to work/exp4/ so they can be reused by exp3 and theory_transport.
"""
import argparse
import json
import time

import numpy as np
from scipy.stats import spearmanr

from common import (OOD_BENCH, RESULTS, WORK, auroc, caliper_match, check_reproduction, ensure_repaired_text,
                    read_jsonl, words, write_json)
from common import REV_HUMAN, REV_SYN


def datasets(limit):
    rev = [{"id": r["id"], "text": r["text"], "y": int(bool(r["is_synthetic"]))} for r in read_jsonl(REV_HUMAN) + read_jsonl(REV_SYN)]
    ood = [{"id": r["id"], "text": r["text"], "y": int(bool(r["is_synthetic"]))} for r in read_jsonl(OOD_BENCH)]
    ind = [{"id": r["id"], "text": r["text"], "y": r["is_synthetic"]} for r in read_jsonl(ensure_repaired_text())]
    if limit:
        rng = np.random.default_rng(0)
        ind = [ind[i] for i in sorted(rng.choice(len(ind), limit, replace=False))]
    return {"reversed_split": rev, "out_of_domain": ood, "in_domain": ind}


class Radar:
    name = "RADAR (trained)"

    def __init__(self, device):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch, self.device = torch, device
        self.tok = AutoTokenizer.from_pretrained("TrustSafeAI/RADAR-Vicuna-7B")
        self.model = AutoModelForSequenceClassification.from_pretrained("TrustSafeAI/RADAR-Vicuna-7B").to(device).eval()

    def score(self, text):
        with self.torch.no_grad():
            enc = self.tok(text, truncation=True, max_length=512, return_tensors="pt").to(self.device)
            p = self.torch.softmax(self.model(**enc).logits, -1)[0, 0].item()
        return {"RADAR (trained)": p}


class GPT2Stats:
    def __init__(self, device):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.device = torch, device
        self.tok = AutoTokenizer.from_pretrained("gpt2")
        self.model = AutoModelForCausalLM.from_pretrained("gpt2").to(device).eval()

    def score(self, text):
        t = self.torch
        with t.no_grad():
            ids = self.tok(text, return_tensors="pt", truncation=True, max_length=512)["input_ids"].to(self.device)
            if ids.shape[1] < 3:
                return None
            logits = self.model(ids).logits[0, :-1]
            target = ids[0, 1:]
            lp = t.log_softmax(logits, -1)
            ll = lp.gather(1, target[:, None]).squeeze(1)
            rank = (lp > ll[:, None]).sum(1) + 1
            logrank = t.log(rank.float())
        mll, mlr = ll.mean().item(), logrank.mean().item()
        # orient so that HIGHER = more likely synthetic: machine text has higher likelihood, lower log-rank
        return {"GPT-2 log-likelihood": mll, "GPT-2 log-rank": -mlr, "GPT-2 LRR": -mll / max(mlr, 1e-6)}


def run(detector, data, tag):
    out = WORK / "exp4" / f"{tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"]: r for r in read_jsonl(out)} if out.exists() else {}
    t0 = time.time()
    with open(out, "a", encoding="utf-8") as fh:
        for k, r in enumerate(data):
            if r["id"] in done:
                continue
            s = detector.score(r["text"])
            rec = {"id": r["id"], "y": r["y"], "words": words(r["text"]), "scores": s}
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            done[r["id"]] = rec
            if len(done) % 200 == 0:
                print(f"  {tag}: {len(done)}/{len(data)}  {time.time() - t0:.0f}s", flush=True)
    return [done[r["id"]] for r in data if r["id"] in done]


def cap(recs):
    out = {}
    ids = [r["id"] for r in recs]
    y = np.array([r["y"] for r in recs])
    L = np.array([r["words"] for r in recs], dtype=float)
    matched = np.zeros(len(recs), bool)
    matched[caliper_match(ids, y.tolist(), L.tolist())] = True
    names = sorted({k for r in recs if r["scores"] for k in r["scores"]})
    for n in names:
        s = np.array([r["scores"][n] if r["scores"] else np.nan for r in recs], dtype=float)
        ok = ~np.isnan(s)
        out[n] = {"n": int(ok.sum()), "auroc": auroc(y[ok], s[ok]), "wordcount_same_rows": auroc(y[ok], -L[ok]),
                  "cap_step3_matched_auroc": auroc(y[ok & matched], s[ok & matched]), "matched_n": int((ok & matched).sum()),
                  "spearman_score_vs_length": float(spearmanr(s[ok], L[ok]).correlation)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--indomain-limit", type=int, default=0)
    ap.add_argument("--skip-radar", action="store_true")
    a = ap.parse_args()
    check_reproduction()
    data = datasets(a.indomain_limit)
    dets = [("gpt2stats", GPT2Stats(a.device))] + ([] if a.skip_radar else [("radar", Radar(a.device))])
    res = {}
    for dname, det in dets:
        for setting, rows in data.items():
            tag = f"{dname}_{setting}" + (f"_limit{a.indomain_limit}" if setting == "in_domain" and a.indomain_limit else "")
            recs = run(det, rows, tag)
            r = cap(recs)
            res.setdefault(setting, {}).update(r)
            for n, v in r.items():
                print(f"[{setting}] {n:22s} AUROC {v['auroc']:.3f}  word count {v['wordcount_same_rows']:.3f}  "
                      f"matched {v['cap_step3_matched_auroc']:.3f} (n={v['matched_n']})  rho(len) {v['spearman_score_vs_length']:+.2f}")
    write_json(RESULTS / ("exp4_more_detectors" + (f"_limit{a.indomain_limit}" if a.indomain_limit else "") + ".json"), res)


if __name__ == "__main__":
    main()
