#!/usr/bin/env python3
"""One loader for every detector whose per-document scores were retained.

Three analyses read the same thirteen score vectors: the CAP table, the bootstrap intervals and the
operating-point and protocol-robustness checks. Loading them in three places invites three slightly
different row sets, so they are loaded here once.

cap_cross_detector.py deliberately keeps its own loading code. It is the script that produced the
table in the paper and has been checked cell by cell against it, so it is left alone. Instead, this
module verifies itself against that script's output: every AUROC it computes must equal the value in
results/cap_cross_detector.json to within 1e-12, and `load_all` raises if one does not. A row set that
drifts is therefore a failure rather than a silent disagreement between two tables in the same paper.

Orientation, word counts and the caliper rule are the same as in cap_cross_detector.py, and the
caliper subset is a function of the rows alone, so it is identical for every detector on a given row
set.

Not importable as a script; it has no main.
"""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]  # the root of this package
WEBMIX = ROOT
RESULTS = Path(__file__).resolve().parents[1] / "results"
SCORES = RESULTS / "scores"
CAP_JSON = RESULTS / "cap_cross_detector.json"

INDOMAIN_OOF = WEBMIX / "results/verified_indomain/evaluate-cached/oof_predictions.jsonl"
OOD_BENCH = WEBMIX / "data/ood_v2/ood_large_benchmark.jsonl"
OOD_SYNDET = WEBMIX / "historical/results/ood_eval_v2/syndet_ood_v2_predictions.csv"
OOD_ROBERTA = WEBMIX / "historical/results/ood_eval_v2/roberta_ood_v2_predictions.csv"

CALIPER_WORDS = 5
CALIPER_FRACTION = 0.05

# The short names used in the paper's tables, keyed by the detector name the CAP file carries. Keeping
# the mapping here means a new analysis prints the same labels as the existing ones.
SHORT_NAMES = {
    "SynDet-Lite 19 features (in-domain, out-of-fold)": "SynDet-Lite, 19 features (in-domain)",
    "log word count alone (in-domain, out-of-fold)": "Word count alone (positive control)",
    "SynDet-Lite on residualized features (in-domain, out-of-fold)":
        "SynDet-Lite, residualized features (in-domain)",
    "SynDet-Lite 19 features (OOD)": "SynDet-Lite, 19 features (OOD)",
    "RoBERTa-base fine-tuned (OOD)": "RoBERTa-base, fine-tuned (OOD)",
    "Binoculars, Falcon-7B / Falcon-7B-Instruct (OOD)": "Binoculars, Falcon-7B pair",
    "Binoculars, GPT-2-large / GPT-2-XL (OOD)": "Binoculars, GPT-2-large / GPT-2-XL",
    "Binoculars, GPT-2 / GPT-2-medium (OOD)": "Binoculars, GPT-2 / GPT-2-medium",
    "DetectGPT, GPT-2 + T5-small, 100 perturbations": "DetectGPT, 100 perturbations",
    "DetectGPT, GPT-2 + T5-small, 25 perturbations": "DetectGPT, 25 perturbations",
    "Fast-DetectGPT, Falcon-7B pair": "Fast-DetectGPT, Falcon-7B pair",
    "Fast-DetectGPT, GPT-2 white-box": "Fast-DetectGPT, GPT-2 white-box",
    "Qwen2.5-32B judge, one-word verdict": "LLM judge, Qwen2.5-32B",
}


class Detector:
    """One detector's rows, oriented so that a larger score means more synthetic."""

    def __init__(self, name, setting, ids, labels, scores, lengths, groups=None, source=""):
        self.name = name
        self.short = SHORT_NAMES.get(name, name)
        self.setting = setting
        self.ids = np.asarray(ids)
        self.labels = np.asarray(labels, dtype=int)
        self.scores = np.asarray(scores, dtype=float)
        self.lengths = np.asarray(lengths, dtype=float)
        # Component ids for the in-domain rows, where a document and its rewrites share one component
        # and must therefore be resampled together. Out of domain each document stands alone.
        self.groups = np.asarray(groups) if groups is not None else self.ids
        self.source = source

    @property
    def n(self):
        return int(self.labels.size)

    @property
    def auroc(self):
        return float(roc_auc_score(self.labels, self.scores))

    def matched(self):
        """Indices of the CAP Step 3 caliper-matched subset, sorted."""
        if getattr(self, "_matched", None) is None:
            self._matched = np.asarray(
                caliper_match(self.ids.tolist(), self.labels.tolist(), self.lengths.tolist()),
                dtype=int,
            )
        return self._matched


def caliper_match(ids, labels, lengths, words=CALIPER_WORDS, fraction=CALIPER_FRACTION,
                  order="ascending", rng=None):
    """Greedy caliper matching of synthetic rows to human rows on word count.

    `order` controls the sequence synthetic rows are matched in, which is the only discretion in the
    rule; the default reproduces cap_cross_detector.py exactly. The alternatives exist so the
    sensitivity of Step 3 to that discretion can be measured rather than assumed away.
    """
    human = sorted(
        [(lengths[i], ids[i], i) for i in range(len(ids)) if labels[i] == 0],
        key=lambda t: (t[0], t[1]),
    )
    synthetic = [(lengths[i], ids[i], i) for i in range(len(ids)) if labels[i] == 1]
    if order == "ascending":
        synthetic.sort(key=lambda t: (t[0], t[1]))
    elif order == "descending":
        synthetic.sort(key=lambda t: (-t[0], t[1]))
    elif order == "random":
        if rng is None:
            raise ValueError("random order needs a generator")
        synthetic.sort(key=lambda t: (t[0], t[1]))
        synthetic = [synthetic[i] for i in rng.permutation(len(synthetic))]
    else:
        raise ValueError(f"unknown order {order!r}")

    used, keep = set(), []
    for length, _sid, sidx in synthetic:
        tolerance = max(words, fraction * length)
        best = None
        for hlength, hid, hidx in human:
            if hidx in used:
                continue
            gap = abs(hlength - length)
            if best is None or gap < best[0] or (gap == best[0] and hid < best[1]):
                best = (gap, hid, hidx)
        if best is not None and best[0] <= tolerance:
            used.add(best[2])
            keep.extend([sidx, best[2]])
    return sorted(keep)


def _read_csv(path, word_counts):
    ids, labels, scores, lengths = [], [], [], []
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["id"] not in word_counts:
                continue
            ids.append(row["id"])
            labels.append(int(row["is_synthetic"]))
            scores.append(float(row["prob_synthetic"]))
            lengths.append(word_counts[row["id"]])
    return ids, labels, scores, lengths


def _read_staged(path, word_counts):
    meta, ids, labels, scores, lengths = {}, [], [], [], []
    for line in path.open(encoding="utf-8"):
        row = json.loads(line)
        if "_meta" in row:
            meta = row["_meta"]
            continue
        if "id" not in row or "score" not in row:
            continue
        ids.append(row["id"])
        labels.append(int(row["label"]))
        scores.append(float(row["score"]))
        lengths.append(float(row["word_count"]) if "word_count" in row else word_counts[row["id"]])
    sign = -1.0 if meta.get("orientation") == "lower_is_synthetic" else 1.0
    return meta, ids, labels, [sign * s for s in scores], lengths


def load_all(verify=True):
    """Every detector with retained per-document scores, in the order the paper's table uses."""
    detectors = []

    rows = [json.loads(line) for line in INDOMAIN_OOF.open(encoding="utf-8")]
    ids = [r["id"] for r in rows]
    labels = [r["label"] for r in rows]
    lengths = [r["length"] for r in rows]
    groups = [r["component"] for r in rows]
    for column, pretty in [
        ("historical_full19_xgb", "SynDet-Lite 19 features (in-domain, out-of-fold)"),
        ("length_only_logistic", "log word count alone (in-domain, out-of-fold)"),
        ("length_residualized_xgb", "SynDet-Lite on residualized features (in-domain, out-of-fold)"),
    ]:
        detectors.append(Detector(
            pretty, "in_domain_out_of_fold", ids, labels,
            [r["scores"][column] for r in rows], lengths, groups=groups,
            source=str(INDOMAIN_OOF.relative_to(ROOT)),
        ))

    word_counts = {}
    with OOD_BENCH.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            word_counts[row["id"]] = len(row["text"].split())

    for path, pretty in [
        (OOD_SYNDET, "SynDet-Lite 19 features (OOD)"),
        (OOD_ROBERTA, "RoBERTa-base fine-tuned (OOD)"),
    ]:
        cid, clab, csc, clen = _read_csv(path, word_counts)
        detectors.append(Detector(pretty, "ood_domain_shift", cid, clab, csc, clen,
                                  source=str(path.relative_to(ROOT))))

    for path in sorted(SCORES.glob("*.jsonl")):
        meta, sid, slab, ssc, slen = _read_staged(path, word_counts)
        detectors.append(Detector(
            meta.get("detector", path.stem), meta.get("setting", "unspecified"),
            sid, slab, ssc, slen, source=str(path.relative_to(ROOT)),
        ))

    if verify:
        _verify(detectors)
    return detectors


def _verify(detectors):
    """Refuse to hand back rows whose AUROC disagrees with the audited CAP output."""
    if not CAP_JSON.exists():
        raise SystemExit(f"{CAP_JSON} is missing, so these rows cannot be verified")
    published = {}
    for record in json.loads(CAP_JSON.read_text(encoding="utf-8"))["detectors"]:
        published[record["detector"]] = record
    problems = []
    for detector in detectors:
        record = published.get(detector.name)
        if record is None:
            problems.append(f"{detector.name}: not in {CAP_JSON.name}")
            continue
        if record["n"] != detector.n:
            problems.append(f"{detector.name}: n {detector.n} against {record['n']}")
        if abs(record["auroc_as_reported"] - detector.auroc) > 1e-12:
            problems.append(
                f"{detector.name}: AUROC {detector.auroc!r} against {record['auroc_as_reported']!r}"
            )
        matched = record.get("step3_matched_subset") or {}
        if matched.get("n") is not None and matched["n"] != int(detector.matched().size):
            problems.append(
                f"{detector.name}: matched n {detector.matched().size} against {matched['n']}"
            )
    if len(published) != len(detectors):
        problems.append(f"{len(detectors)} rows loaded against {len(published)} in {CAP_JSON.name}")
    if problems:
        raise SystemExit("loader disagrees with the CAP output:\n  " + "\n  ".join(problems))
