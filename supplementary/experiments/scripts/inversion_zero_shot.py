#!/usr/bin/env python3
"""CAP Step 5 for detectors we did not build: the reversed-length split, scored by zero-shot detectors.

The reversed-length split (data/original_generation) is the one CAP step whose prediction can fail. A
detector that reads length should rank its classes backwards, because there the human documents are
the shorter class; a detector that reads something else should not care. The feature ensemble's
result on this split is in recompute_original_gen.json. This script puts two zero-shot detectors
through the same test, from their per-document scores:

  Fast-DetectGPT, GPT-2 as both sampling and scoring model, CPU float32
  Binoculars, GPT-2 observer and GPT-2-medium performer, CPU float32

Both were scored with the package's runners on derived/original_generation/original_gen_combined.jsonl
(the two original_generation files concatenated, category written as domain):

  python experiments/scripts/fast_detectgpt_per_document.py --scoring-model gpt2 --device cpu \
      --dtype float32 --max-len 512 --bench derived/original_generation/original_gen_combined.jsonl \
      --out experiments/results/raw/fast_detectgpt_gpt2_cpu_inversion
  python experiments/scripts/binoculars_per_document.py --observer gpt2 --performer gpt2-medium \
      --device cpu --bench derived/original_generation/original_gen_combined.jsonl \
      --out experiments/results/raw/binoculars_gpt2_pair_cpu_inversion

For each detector it reports, on the rows the detector scored: AUROC with a 95% interval, word count
alone on the same rows (shorter means synthetic, CAP Step 1), the Step 3 length-matched AUROC with the
caliper and matching rule of detector_scores.py, the rank correlation between score and word count,
and the same figures restricted to the four categories both classes hold. It then compares each
zero-shot detector with the nineteen-feature ensemble on the rows both scored, as a paired bootstrap.

Before the two runs, the recorded Fast-DetectGPT GPT-2 run on the out-of-domain set was repeated on the
machine that produced them (raw/fast_detectgpt_gpt2_cpu_repeat.json(l)). The script compares the two
runs document by document and writes the result under "repeat_of_recorded_run".

Intervals: 2,000 resamples, rows resampled within class, seed 42, percentile endpoints, as elsewhere in
the paper. Deterministic; writes results/inversion_zero_shot.json.

    python experiments/scripts/inversion_zero_shot.py
"""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import bootstrap_cap_table as bs
import detector_scores as ds

RESULTS = Path(__file__).resolve().parents[1] / "results"
RESAMPLES = 2000
SEED = 42
SHARED_CATEGORIES = ("blog_post", "news_article", "product_review", "qa_explanation")

ZERO_SHOT = {
    "Fast-DetectGPT, GPT-2 (CPU float32)": ("raw/fast_detectgpt_gpt2_cpu_inversion.jsonl", 1.0),
    "Binoculars, GPT-2 / GPT-2-medium (CPU float32)": ("raw/binoculars_gpt2_pair_cpu_inversion.jsonl", -1.0),
}
REPEAT = ("raw/fast_detectgpt_gpt2_cpu.jsonl", "raw/fast_detectgpt_gpt2_cpu_repeat.jsonl")
ENSEMBLE = {
    "SynDet-Lite, 19 features": "scores/syndet_recomputed_full19_original_gen.csv",
    "SynDet-Lite, 15 verified features": "scores/syndet_recomputed_verified15_original_gen.csv",
}


def load_zero_shot(relative, sign):
    """Per-document scores in file order, which is the order of the scored benchmark file."""
    rows = {}
    for line in (RESULTS / relative).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("score") is None:
            continue
        rows[record["id"]] = {"score": sign * float(record["score"]), "label": int(record["label"]),
                              "category": record.get("domain", ""), "words": int(record["word_count"])}
    return rows


def load_ensemble(relative):
    rows = {}
    with (RESULTS / relative).open(newline="", encoding="utf-8") as handle:
        for record in csv.DictReader(handle):
            rows[record["id"]] = {"score": float(record["prob_synthetic"]), "label": int(record["is_synthetic"]),
                                  "category": record["category"], "words": int(record["word_count"])}
    return rows


def auroc(labels, scores):
    labels = np.asarray(labels)
    if labels.min() == labels.max():
        return None
    return float(roc_auc_score(labels, scores))


def bootstrap(labels, scores):
    """The interval every out-of-domain row set in the paper uses: bootstrap_cap_table's stratified draw."""
    labels = np.asarray(labels)
    draws = bs.stratified_draws(labels, np.random.default_rng(bs.SEED), bs.RESAMPLES)
    bounds = bs.interval(labels, np.asarray(scores, dtype=float), draws)
    return [bounds["ci_low"], bounds["ci_high"]]


def evaluate(rows):
    ids = list(rows)
    labels = [rows[i]["label"] for i in ids]
    scores = [rows[i]["score"] for i in ids]
    words = [rows[i]["words"] for i in ids]
    matched = ds.caliper_match(ids, labels, words)
    cell = {
        "n": len(ids), "n_human": int(len(ids) - sum(labels)), "n_synthetic": int(sum(labels)),
        "mean_words_human": float(np.mean([w for w, y in zip(words, labels) if y == 0])),
        "mean_words_synthetic": float(np.mean([w for w, y in zip(words, labels) if y == 1])),
        "auroc": auroc(labels, scores),
        "auroc_ci95": bootstrap(labels, scores),
        "word_count_ci95": bootstrap(labels, [-w for w in words]),
        "step1_word_count_only_auroc": auroc(labels, [-w for w in words]),
        "step3_matched": {"n": len(matched),
                          "auroc": auroc([labels[i] for i in matched], [scores[i] for i in matched]),
                          "word_count_only_auroc": auroc([labels[i] for i in matched], [-words[i] for i in matched])},
        "spearman_score_vs_word_count": float(spearmanr(scores, words).correlation),
    }
    return cell


def paired(rows_a, rows_b, rng):
    ids = [i for i in rows_a if i in rows_b]
    labels = np.asarray([rows_a[i]["label"] for i in ids])
    a = np.asarray([rows_a[i]["score"] for i in ids])
    b = np.asarray([rows_b[i]["score"] for i in ids])
    human, synthetic = np.flatnonzero(labels == 0), np.flatnonzero(labels == 1)
    differences = []
    for _ in range(RESAMPLES):
        index = np.concatenate([rng.choice(human, human.size), rng.choice(synthetic, synthetic.size)])
        differences.append(roc_auc_score(labels[index], a[index]) - roc_auc_score(labels[index], b[index]))
    return {"n": len(ids), "auroc_a": auroc(labels, a), "auroc_b": auroc(labels, b),
            "difference_a_minus_b": auroc(labels, a) - auroc(labels, b),
            "difference_ci95": [float(np.percentile(differences, 2.5)), float(np.percentile(differences, 97.5))]}


def repeat_check():
    """The recorded run against its repeat: same documents, same labels, how far apart the scores are."""
    recorded, repeat = (load_zero_shot(relative, 1.0) for relative in REPEAT)
    ids = [i for i in recorded if i in repeat]
    labels = [recorded[i]["label"] for i in ids]
    differences = [abs(recorded[i]["score"] - repeat[i]["score"]) for i in ids]
    return {"files": list(REPEAT), "n_recorded": len(recorded), "n_repeat": len(repeat), "n_shared": len(ids),
            "labels_agree": all(recorded[i]["label"] == repeat[i]["label"] for i in ids),
            "auroc_recorded": auroc(labels, [recorded[i]["score"] for i in ids]),
            "auroc_repeat": auroc(labels, [repeat[i]["score"] for i in ids]),
            "max_abs_score_difference": max(differences),
            "documents_with_identical_score": sum(d == 0 for d in differences)}


def main():
    detectors = {name: load_zero_shot(*spec) for name, spec in ZERO_SHOT.items()}
    report = {"split": "data/original_generation, human documents shorter than synthetic",
              "resamples": bs.RESAMPLES, "seed": bs.SEED,
              "interval": "bootstrap_cap_table.stratified_draws, rows resampled within class, percentile endpoints",
              "detectors": {}, "feature_ensemble_from_recompute_original_gen": {}, "paired_with_ensemble": {}}
    for name, rows in detectors.items():
        cell = evaluate(rows)
        restricted = {i: r for i, r in rows.items() if r["category"] in SHARED_CATEGORIES}
        cell["four_shared_categories"] = evaluate(restricted)
        report["detectors"][name] = cell
    # The ensemble's figures are read from the file the paper quotes, not recomputed here, so the two
    # tables cannot drift apart. Its per-document scores are used only for the paired comparison.
    recomputed = json.loads((RESULTS / "recompute_original_gen.json").read_text(encoding="utf-8"))
    for key, label in (("full19", "SynDet-Lite, 19 features"), ("verified15", "SynDet-Lite, 15 verified features")):
        entry = recomputed["feature_sets"][key]
        report["feature_ensemble_from_recompute_original_gen"][label] = {
            "all_rows": {k: entry["all_rows"][k] for k in ("n", "auroc", "bootstrap",
                         "step1_word_count_only_auroc_shorter_is_synthetic", "step3_matched",
                         "spearman_score_to_word_count")},
            "four_shared_categories": {k: entry["categories_in_both_classes"][k] for k in (
                "n", "auroc", "bootstrap", "step1_word_count_only_auroc_shorter_is_synthetic", "step3_matched")},
        }
    report["repeat_of_recorded_run"] = repeat_check()
    ensemble = load_ensemble(ENSEMBLE["SynDet-Lite, 19 features"])
    for name in ZERO_SHOT:
        report["paired_with_ensemble"][name] = paired(detectors[name], ensemble, np.random.default_rng(bs.SEED))
    out = RESULTS / "inversion_zero_shot.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    for name, cell in report["detectors"].items():
        s3 = cell["step3_matched"]
        print(f"{name:50s} n={cell['n']:3d} AUROC {cell['auroc']:.3f} [{cell['auroc_ci95'][0]:.3f}, "
              f"{cell['auroc_ci95'][1]:.3f}]  word count {cell['step1_word_count_only_auroc']:.3f}  "
              f"matched {s3['auroc']:.3f} on {s3['n']}  rho {cell['spearman_score_vs_word_count']:+.2f}  "
              f"four categories {cell['four_shared_categories']['auroc']:.3f} "
              f"(matched {cell['four_shared_categories']['step3_matched']['auroc']:.3f})")
    for name, cell in report["feature_ensemble_from_recompute_original_gen"].items():
        a = cell["all_rows"]
        print(f"{name:50s} n={a['n']:3d} AUROC {a['auroc']:.3f} [{a['bootstrap']['ci_low']:.3f}, "
              f"{a['bootstrap']['ci_high']:.3f}]  matched {a['step3_matched']['auroc']:.3f} on {a['step3_matched']['n']}")
    for name, cell in report["paired_with_ensemble"].items():
        print(f"paired, {name} minus ensemble on {cell['n']} rows: {cell['difference_a_minus_b']:+.3f} "
              f"[{cell['difference_ci95'][0]:+.3f}, {cell['difference_ci95'][1]:+.3f}]")
    r = report["repeat_of_recorded_run"]
    print(f"repeat of the recorded Fast-DetectGPT GPT-2 run: AUROC {r['auroc_recorded']!r} recorded, "
          f"{r['auroc_repeat']!r} repeated, largest per-document difference {r['max_abs_score_difference']:.2e} "
          f"over {r['n_shared']} documents")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
