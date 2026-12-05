#!/usr/bin/env python3
"""How much each generator shortens what it rewrites, in domain and out of domain.

Two questions, both answered by counting words, with no model and no fitting.

  1. In domain, is the length gap one generator's habit? For every generation-1 rewrite whose seed
     document is in the released 2,000-document seed pool, compare the seed's word count with the
     rewrite's, per generator family. The two serving names of Llama-3.1-8B are counted as one family,
     as everywhere else in the paper.
  2. Out of domain, where the sources are short, how far apart are the classes in length for each
     released generator file, and what does word count alone score there (CAP Step 1)?

Word count is len(text.split()), the rule every script in this package uses. Rows the JSON reader
cannot parse are skipped and counted. Deterministic; writes results/generator_length_check.json.

    python experiments/scripts/generator_length_check.py
"""

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(__file__).resolve().parents[1] / "results"

FAMILY = {"llama-3.1-8b-instant": "llama-3.1-8b"}
OOD_FILES = ["ood_large_benchmark", "ood_eval_qwen3b", "ood_eval_llama8b", "ood_eval_gpt4o_mini", "ood_eval_gpt4o"]


def read(path):
    rows, skipped = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            skipped += 1
    return rows, skipped


def words(text):
    return len(text.split())


def in_domain():
    seed_rows, _ = read(ROOT / "data/seed/seed_corpus.jsonl")
    seed = {row["id"]: words(row["text"]) for row in seed_rows}
    train, skipped = read(ROOT / "data/benchmark/webmix_collapse_v5_train.jsonl")
    pairs = defaultdict(list)
    unmatched = 0
    for row in train:
        if not row["is_synthetic"]:
            continue
        match = re.search(r"(c4_\d+)", row["id"])
        if not match or match.group(1) not in seed:
            unmatched += 1
            continue
        family = FAMILY.get(row.get("model"), row.get("model"))
        pairs[family].append((seed[match.group(1)], words(row["text"])))
    families = {}
    for family, values in sorted(pairs.items(), key=lambda item: -len(item[1])):
        array = np.asarray(values, dtype=float)
        families[family] = {
            "n_rewrites_with_seed_in_pool": int(len(array)),
            "seed_mean_words": round(float(array[:, 0].mean()), 1),
            "rewrite_mean_words": round(float(array[:, 1].mean()), 1),
            "ratio_of_means": round(float(array[:, 0].mean() / array[:, 1].mean()), 2),
            "median_per_pair_ratio": round(float(np.median(array[:, 0] / array[:, 1])), 2),
            "share_of_rewrites_shorter_than_seed": round(float((array[:, 1] < array[:, 0]).mean()), 3),
        }
    ratios = [value["ratio_of_means"] for value in families.values()]
    return {"families": families, "n_matched": int(sum(len(v) for v in pairs.values())),
            "n_unmatched": unmatched, "rows_skipped_by_reader": skipped,
            "ratio_of_means_range": [min(ratios), max(ratios)]}


def out_of_domain():
    report = {}
    for name in OOD_FILES:
        rows, skipped = read(ROOT / f"data/ood_v2/{name}.jsonl")
        label = np.asarray([1 if row["is_synthetic"] in (1, True) else 0 for row in rows])
        count = np.asarray([words(row["text"]) for row in rows], dtype=float)
        generators = sorted({str(row.get("source_model")) for row in rows if row["is_synthetic"] in (1, True)})
        entry = {
            "generators": generators, "n": int(len(rows)), "n_synthetic": int(label.sum()),
            "rows_skipped_by_reader": skipped,
            "human_mean_words": round(float(count[label == 0].mean()), 1),
            "synthetic_mean_words": round(float(count[label == 1].mean()), 1),
            "human_to_synthetic_ratio": round(float(count[label == 0].mean() / count[label == 1].mean()), 2),
            "word_count_only_auroc": round(float(roc_auc_score(label, -count)), 3),
            "per_domain": {},
        }
        for domain in sorted({row.get("domain") for row in rows}):
            index = np.asarray([row.get("domain") == domain for row in rows])
            if len(set(label[index])) == 2:
                entry["per_domain"][domain] = {
                    "human_to_synthetic_ratio": round(float(count[index & (label == 0)].mean()
                                                            / count[index & (label == 1)].mean()), 2),
                    "word_count_only_auroc": round(float(roc_auc_score(label[index], -count[index])), 3)}
        report[name] = entry
    return report


def main():
    result = {"word_count_rule": "len(text.split())",
              "auroc_orientation": "word count alone, shorter means synthetic",
              "in_domain_compression_by_family": in_domain(),
              "out_of_domain_by_file": out_of_domain()}
    out = RESULTS / "generator_length_check.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    fam = result["in_domain_compression_by_family"]
    print(f"in domain, {fam['n_matched']} rewrites with a seed in the pool; ratio of means per family "
          f"{fam['ratio_of_means_range'][0]} to {fam['ratio_of_means_range'][1]}")
    for family, value in fam["families"].items():
        print(f"  {family:38s} n={value['n_rewrites_with_seed_in_pool']:4d} seed {value['seed_mean_words']:6.1f} "
              f"rewrite {value['rewrite_mean_words']:6.1f} ratio {value['ratio_of_means']:.2f}")
    for name, value in result["out_of_domain_by_file"].items():
        print(f"  {name:22s} H/S {value['human_to_synthetic_ratio']:.2f}  word count alone "
              f"{value['word_count_only_auroc']:.3f}  ({', '.join(value['generators'])})")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
