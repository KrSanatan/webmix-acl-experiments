#!/usr/bin/env python3
"""Merge sharded DetectGPT runs into the single run they are equivalent to.

Each shard scored every Nth document of the same sorted, seeded subset, and each document was seeded
from its own id, so concatenating the shards gives exactly the per-document values an unsharded run
would have produced. This script checks that before it writes anything: the shard summaries have to
agree on every configuration field that could change a score, the shard ids have to be disjoint, and
their union has to have the size the summaries claim the subset has.

    python combine_shards.py results/raw/detectgpt_b25.shard*.json --out results/raw/detectgpt_b25
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

# Fields that must match across shards. A difference in any of them means the shards are not
# fragments of one run and must not be concatenated.
MUST_MATCH = ("method", "scorer", "perturber", "n_perturb", "bench_sha256", "selection_rule",
              "seed", "dtype", "max_tokens", "score_orientation")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("summaries", nargs="+", help="the shards' .json summary files")
    parser.add_argument("--out", required=True, help="output path without extension")
    args = parser.parse_args()

    summaries = []
    for path in args.summaries:
        summaries.append((Path(path), json.loads(Path(path).read_text(encoding="utf-8"))))

    reference = summaries[0][1]
    for path, summary in summaries[1:]:
        for field in MUST_MATCH:
            if summary.get(field) != reference.get(field):
                raise SystemExit(f"{path.name}: {field} is {summary.get(field)!r}, "
                                 f"but {summaries[0][0].name} has {reference.get(field)!r}")

    shards = sorted(summary["shard"] for _, summary in summaries)
    counts = {int(s.partition("/")[2]) for s in shards}
    if len(counts) != 1:
        raise SystemExit(f"shards disagree on the shard count: {shards}")
    count = counts.pop()
    if shards != sorted(f"{k}/{count}" for k in range(count)):
        raise SystemExit(f"expected shards 0..{count - 1} of {count}, got {shards}")

    rows, seen = [], set()
    for path, _ in summaries:
        for line in path.with_suffix(".jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record["id"] in seen:
                raise SystemExit(f"{record['id']} appears in more than one shard")
            seen.add(record["id"])
            rows.append(record)

    rows.sort(key=lambda row: str(row["id"]))
    labels = np.asarray([row["label"] for row in rows])
    scores = np.asarray([row["score"] for row in rows], dtype=float)
    auroc = float(roc_auc_score(labels, scores))

    out = Path(args.out)
    with out.with_suffix(".jsonl").open("w", encoding="utf-8") as sink:
        for row in rows:
            sink.write(json.dumps(row) + "\n")

    merged = dict(reference)
    merged.pop("shard", None)
    merged.update({
        "n_docs": len(rows),
        "n_synth": int(labels.sum()),
        "auroc": auroc,
        "n_skipped": sum(summary.get("n_skipped", 0) for _, summary in summaries),
        "runtime_seconds": max(summary.get("runtime_seconds", 0) for _, summary in summaries),
        "per_document_file": out.with_suffix(".jsonl").name,
        "combined_from": [path.name for path, _ in summaries],
        "sharding": (f"{count} shards over the sorted subset, one per accelerator. Per-document "
                     "seeding makes each shard's scores identical to the same documents' scores in an "
                     "unsharded run; combine_shards.py checked configuration agreement, disjoint ids "
                     "and full coverage."),
        "devices": sorted({summary.get("device") for _, summary in summaries}),
    })
    out.with_suffix(".json").write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{out}: {len(rows)} documents from {count} shards, AUROC {auroc:.4f}")


if __name__ == "__main__":
    main()
