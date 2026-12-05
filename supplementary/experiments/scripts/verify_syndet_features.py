#!/usr/bin/env python3
"""Check syndet_features.py against the released in-domain feature caches.

Nothing downstream is allowed to trust the port until this passes. The claim being tested is narrow
and checkable: for a document the caches already hold, does the port produce the cached numbers?

Two kinds of deviation are expected and are not failures.

  * Signals 2, 3 and the first two features of signal 5 are pure Python over whitespace tokens and
    gzip, so they should agree to the last bit. Anything above 1e-12 there is a real difference in
    the port and is reported as a failure.
  * Signal 1 runs GPT-2 and signal 5's two similarity features run a sentence encoder. The caches
    were written on Apple MPS in float32; this host runs the same weights on CPU. Different kernels
    accumulate in a different order, so agreement is to roughly float32 precision rather than
    exactly. Signal 4 runs spaCy, where a different model build would move sentence boundaries and
    therefore every one of its four features, so it is the one family where a wide deviation would
    mean the environment differs rather than the port.

The tolerances below encode that: a tight one for the deterministic families, a loose one for the
three that depend on a model, and a separate report of the rank correlation between port and cache
across the sample, because what the classifier consumes is the ordering.

    python verify_syndet_features.py [--sample 300] [--seed 42]
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import syndet_features as sf

ROOT = Path(__file__).resolve().parents[2]  # the root of this package
WEBMIX = ROOT
TRAIN = WEBMIX / "data/benchmark/webmix_collapse_v5_train.jsonl"
CACHES = WEBMIX / "historical/experiments/results"
RESULTS = Path(__file__).resolve().parents[1] / "results"

CACHE_FILES = {
    "s1": "signal1_perplexity.jsonl",
    "s2": "signal2_lexical.jsonl",
    "s3": "signal3_burstiness.jsonl",
    "s4": "signal4_syntactic.jsonl",
    "s5": "signal5_similarity.jsonl",
}
FAMILY_FEATURES = {
    "s1": sf.S1_FEATURES, "s2": sf.S2_FEATURES, "s3": sf.S3_FEATURES,
    "s4": sf.S4_FEATURES, "s5": sf.S5_FEATURES,
}
# Which features must match to the bit, and which are allowed float32-level drift.
DETERMINISTIC = set(sf.S2_FEATURES) | set(sf.S3_FEATURES) | {
    "sim_compression_ratio", "sim_trigram_repetition"
}
TIGHT = 1e-12
LOOSE = 1e-3  # relative, for the model-dependent features


def load_caches():
    caches = {}
    for family, name in CACHE_FILES.items():
        rows = {}
        for line in (CACHES / name).open(encoding="utf-8"):
            row = json.loads(line)
            rows[row["id"]] = row
        caches[family] = rows
    return caches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    texts = {}
    labels = {}
    for line in TRAIN.open(encoding="utf-8"):
        row = json.loads(line)
        texts[row["id"]] = row["text"]
        labels[row["id"]] = int(row["is_synthetic"])

    caches = load_caches()
    common = set(texts)
    for family in CACHE_FILES:
        common &= set(caches[family])
    common = sorted(common)

    rng = np.random.default_rng(args.seed)
    human = [i for i in common if labels[i] == 0]
    synthetic = [i for i in common if labels[i] == 1]
    take = args.sample // 2
    picked = sorted(
        [human[i] for i in rng.choice(len(human), size=min(take, len(human)), replace=False)]
        + [synthetic[i] for i in rng.choice(len(synthetic), size=min(take, len(synthetic)),
                                            replace=False)]
    )

    print(f"documents in all five caches: {len(common)}")
    print(f"checking {len(picked)} of them\n")

    observed = {feature: [] for feature in sf.ALL_FEATURES}
    expected = {feature: [] for feature in sf.ALL_FEATURES}
    declined = []
    for doc_id in picked:
        features = sf.extract(texts[doc_id])
        if features is None:
            declined.append(doc_id)
            continue
        for family, names in FAMILY_FEATURES.items():
            for name in names:
                observed[name].append(features[name])
                expected[name].append(caches[family][doc_id][name])

    report = {
        "analysis": "port_of_the_training_time_feature_extractors_against_the_released_caches",
        "sample": len(picked),
        "seed": args.seed,
        "documents_in_all_five_caches": len(common),
        "port_declined_to_score": declined,
        "features": {},
    }

    failures = []
    header = f"{'feature':26s} {'max abs dev':>12s} {'max rel dev':>12s} {'exact':>7s} {'spearman':>9s}"
    print(header)
    print("-" * len(header))
    for name in sf.ALL_FEATURES:
        got = np.asarray(observed[name], dtype=float)
        want = np.asarray(expected[name], dtype=float)
        abs_dev = np.abs(got - want)
        scale = np.maximum(np.abs(want), 1e-12)
        rel_dev = abs_dev / scale
        exact = int((abs_dev == 0).sum())
        rho = float(spearmanr(got, want).statistic) if got.size > 2 else float("nan")
        tolerance = TIGHT if name in DETERMINISTIC else LOOSE
        passed = bool((rel_dev.max() <= tolerance) or (abs_dev.max() <= tolerance))
        report["features"][name] = {
            "max_absolute_deviation": float(abs_dev.max()),
            "max_relative_deviation": float(rel_dev.max()),
            "exact_matches": exact,
            "n": int(got.size),
            "spearman_port_vs_cache": rho,
            "tolerance": tolerance,
            "deterministic": name in DETERMINISTIC,
            "passed": passed,
        }
        if not passed:
            failures.append(name)
        mark = "" if passed else "  <-- outside tolerance"
        print(f"{name:26s} {abs_dev.max():12.3e} {rel_dev.max():12.3e} "
              f"{exact:7d} {rho:9.5f}{mark}")

    report["failures"] = failures
    report["verdict"] = "port reproduces the caches" if not failures else "port disagrees"
    out = RESULTS / "verify_syndet_features.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"\ndeclined to score: {len(declined)}")
    print(f"verdict: {report['verdict']}")
    if failures:
        print("families outside tolerance: " + ", ".join(failures))
    print(f"wrote {out}")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
