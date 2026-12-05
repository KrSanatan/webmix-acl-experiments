#!/usr/bin/env python3
"""Word-count distributions for every released split, which the paper's scope statement quotes.

The paper states the length regime it audits, in the abstract, in the discussion and in limitation (4),
and those sentences quote medians and the fraction of documents below 200 words. This script is where
those figures come from. It reads the released JSONL files, counts words the same way every runner in
this package does (whitespace split on the document text), and writes one JSON file.

It also checks the one claim that is easy to get wrong: that the seed documents, and only the seed
documents, respect the 200 to 1,000-word construction bound. Rewriting compresses, so the rewrites do
not, and a sentence that applied the bound to every document would be false. The output records, for
each split, the fraction of documents under 200 words and whether the bound holds.

    python length_distribution.py --data /path/to/webmix/data --out ../results/length_distribution.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

# (label in the output, path relative to the data directory)
SPLITS = (
    ("seed_corpus", "seed/seed_corpus.jsonl"),
    ("benchmark_master", "benchmark/webmix_collapse_v5_master.jsonl"),
    ("ood_large_benchmark", "ood_v2/ood_large_benchmark.jsonl"),
    ("original_generation_human", "original_generation/original_gen_human.jsonl"),
    ("original_generation_synthetic", "original_generation/original_gen_synthetic.jsonl"),
)

TEXT_KEYS = ("text", "document", "content", "rewrite")
LABEL_KEYS = ("is_synthetic", "label", "synthetic")


def read(path):
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def summarize(words):
    words = np.asarray(words, dtype=float)
    return {
        "n": int(words.size),
        "min": int(words.min()),
        "p5": float(np.percentile(words, 5)),
        "p25": float(np.percentile(words, 25)),
        "median": float(np.median(words)),
        "p75": float(np.percentile(words, 75)),
        "p95": float(np.percentile(words, 95)),
        "max": int(words.max()),
        "mean": float(words.mean()),
        "fraction_under_200_words": float((words < 200).mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="the released data/ directory")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    data = Path(args.data)
    report = {"word_count_rule": "len(text.split()), the rule every runner in this package uses",
              "splits": {}}

    for name, relative in SPLITS:
        path = data / relative
        if not path.exists():
            print(f"note: {relative} is not present, skipping")
            continue
        rows = read(path)
        text_key = next((key for key in TEXT_KEYS if key in rows[0]), None)
        label_key = next((key for key in LABEL_KEYS if key in rows[0]), None)
        words = [len(str(row.get(text_key, "")).split()) for row in rows]
        entry = {"file": relative, "overall": summarize(words)}
        if label_key:
            labels = [int(bool(row.get(label_key))) for row in rows]
            for value, side in ((0, "human"), (1, "synthetic")):
                subset = [word for word, label in zip(words, labels) if label == value]
                if subset:
                    entry[side] = summarize(subset)
        if name == "ood_large_benchmark":
            per_domain = {}
            for row, count in zip(rows, words):
                per_domain.setdefault(row.get("domain", ""), []).append(count)
            entry["per_domain"] = {domain: summarize(counts)
                                   for domain, counts in sorted(per_domain.items())}
        report["splits"][name] = entry
        print(f"{name:32s} n={entry['overall']['n']:6d} median={entry['overall']['median']:6.0f} "
              f"under200={100 * entry['overall']['fraction_under_200_words']:5.1f}%")

    # The construction bound holds for the seeds and for nothing else. Recorded rather than assumed.
    checks = {}
    seed = report["splits"].get("seed_corpus", {}).get("overall")
    if seed:
        checks["seed_corpus_within_200_to_1000_words"] = bool(seed["min"] >= 200 and seed["max"] <= 1000)
    for name in ("benchmark_master", "ood_large_benchmark"):
        overall = report["splits"].get(name, {}).get("overall")
        if overall:
            checks[f"{name}_respects_the_200_word_floor"] = bool(overall["min"] >= 200)
    report["checks"] = checks
    print("\nchecks:", json.dumps(checks))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
