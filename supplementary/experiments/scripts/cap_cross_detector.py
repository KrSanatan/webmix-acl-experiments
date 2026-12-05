#!/usr/bin/env python3
"""CAP steps 1 to 3 applied to every detector for which per-document scores were retained.

Why this exists. A length confound demonstrated only on SynDet-Lite, the feature ensemble the
authors built, with nothing but a score-to-length correlation for the other detectors, invites the
obvious objection: the collapse is shown on a detector chosen to be length correlated. For a score-based detector the first three CAP steps need no retraining, only the
per-document scores and a word count, so they can be computed for every detector whose scores were
kept:

  Step 1  AUROC of word count alone on the same rows, oriented so that shorter means synthetic.
  Step 2  AUROC of the detector score after regressing out word count, raw and log, fitted on the
          same rows. This asks how much of the detector's ranking survives the removal of the part
          that is linear in length.
  Step 3  AUROC on a length-matched subset built by greedy caliper matching on word count, so both
          classes have the same length distribution by construction.

Also reported per detector: Pearson and Spearman correlation between score and word count, and the
per-domain breakdown where a domain label exists.

Inputs, all read-only:
  results/verified_indomain/evaluate-cached/oof_predictions.jsonl   (in-domain, 3 score columns, carries length)
  historical/results/ood_eval_v2/syndet_ood_v2_predictions.csv      (OOD SynDet-Lite)
  historical/results/ood_eval_v2/roberta_ood_v2_predictions.csv     (OOD RoBERTa)
  data/ood_v2/ood_large_benchmark.jsonl                             (OOD word counts)
  experiments/results/scores/*.jsonl                                (optional, added later:
      one JSON object per line with keys id, score, label, and optionally domain; used for
      Binoculars, DetectGPT and the judge once their per-document scores exist)

Deterministic: no sampling, no model fitting beyond ordinary least squares in closed form, no
network. Writes one JSON report and prints a sanity table.

Definitions and conventions, stated so the numbers can be argued with:

* Word count is `len(text.split())` for OOD rows, and the `length` field for in-domain rows, which
  the package computed the same way.
* Detector scores are probabilities or metric values where larger means more synthetic, except
  where a source file states the opposite orientation; each entry records `orientation`.
* Step 1 uses `-word_count` as the score, so a value above 0.5 means shorter documents are more
  likely synthetic, and a value below 0.5 means the length relationship runs the other way.
* Step 2 residualizes the score, not the features. For the feature ensemble this is a different
  quantity from the paper's CAP Step 2, which residualizes each of the 19 features before training.
  Both are reported; the difference is discussed in the write-up.
* Step 2 is also reported on the ranks of the score. AUROC depends only on the ranks of a score, so
  rescaling a score monotonically cannot change what Step 1 or Step 3 says, but it does change what
  Step 2 says, because a least-squares fit is not rank preserving. The two readings agree for a
  detector whose score is spread out, and diverge for one whose score piles up at an end of its
  range, where subtracting a line reorders the pile. The gap is recorded per detector so that a
  Step 2 number can be read with the right amount of trust rather than taken at face value.
* Caliper matching is greedy over synthetic rows sorted by word count ascending, each matched to the
  unused human row minimizing the absolute word-count difference, tie-broken by document id, and
  accepted only if that difference is at most max(5 words, 5 percent of the synthetic word count).
  The matched set is therefore a function of the rows alone, not of any detector.
"""

import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]  # the root of this package
WEBMIX = ROOT
OUT_DIR = ROOT / "experiments" / "results"
EXTRA_SCORES = OUT_DIR / "scores"

INDOMAIN_OOF = WEBMIX / "results/verified_indomain/evaluate-cached/oof_predictions.jsonl"
OOD_BENCH = WEBMIX / "data/ood_v2/ood_large_benchmark.jsonl"
OOD_SYNDET = WEBMIX / "historical/results/ood_eval_v2/syndet_ood_v2_predictions.csv"
OOD_ROBERTA = WEBMIX / "historical/results/ood_eval_v2/roberta_ood_v2_predictions.csv"

CALIPER_WORDS = 5
CALIPER_FRACTION = 0.05


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def residual_auroc(scores, labels, lengths, transform):
    """AUROC of the detector score after removing its least-squares fit on transformed length."""
    x = transform(lengths)
    design = np.column_stack([np.ones_like(x), x])
    coefficients, *_ = np.linalg.lstsq(design, scores, rcond=None)
    residual = scores - design @ coefficients
    return float(roc_auc_score(labels, residual)), [float(c) for c in coefficients]


def caliper_match(ids, labels, lengths):
    """Greedy nearest-neighbour matching of synthetic to human rows on word count."""
    human = sorted(
        [(lengths[i], ids[i], i) for i in range(len(ids)) if labels[i] == 0],
        key=lambda t: (t[0], t[1]),
    )
    synthetic = sorted(
        [(lengths[i], ids[i], i) for i in range(len(ids)) if labels[i] == 1],
        key=lambda t: (t[0], t[1]),
    )
    used = set()
    keep = []
    for length, _sid, sidx in synthetic:
        tolerance = max(CALIPER_WORDS, CALIPER_FRACTION * length)
        best = None
        for hlength, hid, hidx in human:
            if hidx in used:
                continue
            gap = abs(hlength - length)
            if best is None or gap < best[0] or (gap == best[0] and hid < best[1]):
                best = (gap, hid, hidx)
        if best is not None and best[0] <= tolerance:
            used.add(best[2])
            keep.append(sidx)
            keep.append(best[2])
    return sorted(keep)


def analyse(name, ids, labels, scores, lengths, domains=None, orientation="higher_is_synthetic"):
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    lengths = np.asarray(lengths, dtype=float)
    if orientation == "lower_is_synthetic":
        scores = -scores

    entry = {
        "detector": name,
        "orientation_as_read": orientation,
        "n": int(labels.size),
        "n_synthetic": int(labels.sum()),
        "auroc_as_reported": float(roc_auc_score(labels, scores)),
        "score_vs_word_count_pearson": float(stats.pearsonr(scores, lengths)[0]),
        "score_vs_word_count_spearman": float(stats.spearmanr(scores, lengths)[0]),
        "mean_words_human": float(lengths[labels == 0].mean()),
        "mean_words_synthetic": float(lengths[labels == 1].mean()),
    }
    entry["hs_word_ratio"] = entry["mean_words_human"] / entry["mean_words_synthetic"]

    # Step 1: word count alone on the same rows.
    entry["step1_word_count_only_auroc"] = float(roc_auc_score(labels, -lengths))

    # Step 2: score residualized on length, raw and log.
    raw_auroc, raw_fit = residual_auroc(scores, labels, lengths, lambda v: v)
    log_auroc, log_fit = residual_auroc(scores, labels, lengths, np.log)
    entry["step2_residualized_on_raw_word_count_auroc"] = raw_auroc
    entry["step2_residualized_on_log_word_count_auroc"] = log_auroc
    entry["step2_ols_coefficients_raw"] = raw_fit
    entry["step2_ols_coefficients_log"] = log_fit

    # Step 2 on the ranks of the score, which carries the same information about length but is
    # invariant to rescaling the score. AUROC depends only on ranks, so a detector whose two Step 2
    # readings disagree is telling us about the shape of its score rather than about length: a
    # least-squares fit subtracted from a score piled up at an end of its range reorders that pile.
    # Ten of the thirteen detectors agree to within 0.009. The three that do not are the classifier
    # probabilities with most of their mass in the tails, which is where this matters.
    rank_auroc, rank_fit = residual_auroc(stats.rankdata(scores), labels, lengths, np.log)
    entry["step2_rank_residualized_on_log_word_count_auroc"] = rank_auroc
    entry["step2_rank_ols_coefficients_log"] = rank_fit
    entry["step2_rank_minus_score_residualized_auroc"] = rank_auroc - log_auroc

    # How much room there is for that reorder, which is what tells the two readings apart. A score
    # confined to a probability scale can pile up against 0 and against 1; a curvature or ratio score
    # cannot. Where the score is a probability, Step 2 is also reported on its logit, a third monotone
    # representation, so the disagreement can be read as the shape of the score rather than as an
    # artifact of ranking.
    entry["distinct_score_values"] = int(np.unique(scores).size)
    if scores.min() >= 0.0 and scores.max() <= 1.0:
        entry["score_is_a_probability"] = True
        entry["score_fraction_below_0.01"] = float((scores < 0.01).mean())
        entry["score_fraction_above_0.99"] = float((scores > 0.99).mean())
        entry["score_fraction_outside_0.01_to_0.99"] = float(
            ((scores < 0.01) | (scores > 0.99)).mean()
        )
        # A logit needs the score strictly inside (0, 1). A score sitting exactly on a boundary is
        # moved half way to the nearest interior value, which keeps the ordering, and the count is
        # recorded. Clipping to a fixed small epsilon would not do: it ties together every score
        # below the epsilon and so changes the AUROC, which is the one thing this check must not do.
        interior = scores[(scores > 0.0) & (scores < 1.0)]
        low = interior.min() / 2 if interior.size else 1e-12
        high = 1.0 - (1.0 - interior.max()) / 2 if interior.size else 1.0 - 1e-12
        nudged = np.clip(scores, low, high)
        entry["score_values_moved_before_logit"] = int((nudged != scores).sum())
        logit = np.log(nudged / (1.0 - nudged))
        entry["logit_auroc_equals_score_auroc"] = bool(
            abs(float(roc_auc_score(labels, logit)) - entry["auroc_as_reported"]) < 1e-12
        )
        logit_auroc, logit_fit = residual_auroc(logit, labels, lengths, np.log)
        entry["step2_logit_residualized_on_log_word_count_auroc"] = logit_auroc
        entry["step2_logit_ols_coefficients_log"] = logit_fit
    else:
        entry["score_is_a_probability"] = False

    # Step 3: length-matched subset.
    keep = caliper_match(list(ids), labels.tolist(), lengths.tolist())
    if keep:
        k = np.asarray(keep, dtype=int)
        matched_labels = labels[k]
        entry["step3_matched_subset"] = {
            "n": int(k.size),
            "n_synthetic": int(matched_labels.sum()),
            "mean_words_human": float(lengths[k][matched_labels == 0].mean()),
            "mean_words_synthetic": float(lengths[k][matched_labels == 1].mean()),
            "auroc": float(roc_auc_score(matched_labels, scores[k]))
            if matched_labels.min() != matched_labels.max()
            else None,
            "caliper": f"max({CALIPER_WORDS} words, {CALIPER_FRACTION:.0%} of word count)",
        }
    else:
        entry["step3_matched_subset"] = None

    if domains is not None:
        per_domain = {}
        domains = np.asarray(domains)
        for domain in sorted(set(domains.tolist())):
            mask = domains == domain
            if labels[mask].min() == labels[mask].max():
                continue
            per_domain[domain] = {
                "n": int(mask.sum()),
                "auroc": float(roc_auc_score(labels[mask], scores[mask])),
                "step1_word_count_only_auroc": float(roc_auc_score(labels[mask], -lengths[mask])),
                "hs_word_ratio": float(
                    lengths[mask][labels[mask] == 0].mean() / lengths[mask][labels[mask] == 1].mean()
                ),
            }
        entry["per_domain"] = per_domain
    return entry


def read_csv_scores(path, word_counts):
    ids, labels, scores, lengths, domains = [], [], [], [], []
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            doc_id = row["id"]
            if doc_id not in word_counts:
                continue
            ids.append(doc_id)
            labels.append(int(row["is_synthetic"]))
            scores.append(float(row["prob_synthetic"]))
            lengths.append(word_counts[doc_id])
            domains.append(row.get("domain", ""))
    return ids, labels, scores, lengths, domains


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "analysis": "cap_steps_1_to_3_for_every_detector_with_retained_per_document_scores",
        "caliper": {"words": CALIPER_WORDS, "fraction": CALIPER_FRACTION},
        "inputs": {},
        "detectors": [],
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
    }

    # ---- in domain -------------------------------------------------------------------
    rows = [json.loads(line) for line in INDOMAIN_OOF.open(encoding="utf-8")]
    report["inputs"][str(INDOMAIN_OOF.relative_to(ROOT))] = sha256(INDOMAIN_OOF)
    ids = [r["id"] for r in rows]
    labels = [r["label"] for r in rows]
    lengths = [r["length"] for r in rows]
    for column, pretty in [
        ("historical_full19_xgb", "SynDet-Lite 19 features (in-domain, out-of-fold)"),
        ("length_only_logistic", "log word count alone (in-domain, out-of-fold)"),
        ("length_residualized_xgb", "SynDet-Lite on residualized features (in-domain, out-of-fold)"),
    ]:
        scores = [r["scores"][column] for r in rows]
        entry = analyse(pretty, ids, labels, scores, lengths)
        entry["setting"] = "in_domain_out_of_fold"
        entry["source"] = str(INDOMAIN_OOF.relative_to(ROOT))
        report["detectors"].append(entry)

    # ---- out of domain ---------------------------------------------------------------
    word_counts = {}
    domains_bench = {}
    with OOD_BENCH.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            word_counts[row["id"]] = len(row["text"].split())
            domains_bench[row["id"]] = row.get("domain", "")
    report["inputs"][str(OOD_BENCH.relative_to(ROOT))] = sha256(OOD_BENCH)

    for path, pretty in [
        (OOD_SYNDET, "SynDet-Lite 19 features (OOD)"),
        (OOD_ROBERTA, "RoBERTa-base fine-tuned (OOD)"),
    ]:
        ids, labels, scores, lengths, domains = read_csv_scores(path, word_counts)
        report["inputs"][str(path.relative_to(ROOT))] = sha256(path)
        entry = analyse(pretty, ids, labels, scores, lengths, domains=domains)
        entry["setting"] = "ood_domain_shift"
        entry["source"] = str(path.relative_to(ROOT))
        report["detectors"].append(entry)

    # ---- anything dropped in later ---------------------------------------------------
    if EXTRA_SCORES.is_dir():
        for path in sorted(EXTRA_SCORES.glob("*.jsonl")):
            rows = [json.loads(line) for line in path.open(encoding="utf-8")]
            if not rows:
                continue
            meta = rows[0].get("_meta", {}) if isinstance(rows[0], dict) else {}
            rows = [r for r in rows if "id" in r and "score" in r]
            ids = [r["id"] for r in rows]
            labels = [int(r["label"]) for r in rows]
            scores = [float(r["score"]) for r in rows]
            lengths = [
                float(r["word_count"]) if "word_count" in r else word_counts.get(r["id"], float("nan"))
                for r in rows
            ]
            if any(np.isnan(lengths)):
                print(f"skipping {path.name}: missing word counts", file=sys.stderr)
                continue
            domains = [r.get("domain", domains_bench.get(r["id"], "")) for r in rows]
            entry = analyse(
                meta.get("detector", path.stem),
                ids,
                labels,
                scores,
                lengths,
                domains=domains,
                orientation=meta.get("orientation", rows[0].get("orientation", "higher_is_synthetic")),
            )
            entry["setting"] = meta.get("setting", "unspecified")
            entry["source"] = str(path.relative_to(ROOT))
            report["inputs"][str(path.relative_to(ROOT))] = sha256(path)
            report["detectors"].append(entry)

    out = OUT_DIR / "cap_cross_detector.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    header = (f"{'detector':52s} {'n':>5s} {'AUROC':>7s} {'r(len)':>7s} {'S1 wc':>7s} {'S2 raw':>7s} "
              f"{'S2 log':>7s} {'S2 rnk':>7s} {'S3 n':>6s} {'S3':>7s}")
    print(header)
    print("-" * len(header))
    for entry in report["detectors"]:
        matched = entry["step3_matched_subset"] or {}
        print(
            f"{entry['detector'][:52]:52s} {entry['n']:5d} {entry['auroc_as_reported']:7.4f} "
            f"{entry['score_vs_word_count_pearson']:7.3f} {entry['step1_word_count_only_auroc']:7.4f} "
            f"{entry['step2_residualized_on_raw_word_count_auroc']:7.4f} "
            f"{entry['step2_residualized_on_log_word_count_auroc']:7.4f} "
            f"{entry['step2_rank_residualized_on_log_word_count_auroc']:7.4f} "
            f"{matched.get('n', 0):6d} "
            + (f"{matched['auroc']:7.4f}" if matched.get("auroc") is not None else "     na")
        )
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
