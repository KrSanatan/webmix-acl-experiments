#!/usr/bin/env python3
"""Turn an accelerator run's per-document JSONL into a scores file that cap_cross_detector.py can read.

The runners on the accelerator box write `<name>.jsonl` plus a `<name>.json` summary. This script
copies the JSONL into experiments/results/scores/ with one extra first line carrying the metadata
CAP needs: a readable detector name, the score orientation and the evaluation setting. It also
checks the summary's AUROC against a recomputation from the per-document scores, so a truncated or
mismatched file is caught here rather than in the paper.

    python stage_scores.py raw/binoculars_gpt2_pair_cpu \
        --name "Binoculars, GPT-2 and GPT-2-medium" --setting ood_domain_shift
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parents[1] / "results"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stem", help="path to the run without extension, e.g. raw/binoculars_gpt2_pair_cpu")
    parser.add_argument("--name", required=True, help="detector name as it should appear in the report")
    parser.add_argument("--setting", default="ood_domain_shift")
    parser.add_argument("--out-name", default=None, help="file name to write under results/scores/")
    args = parser.parse_args()

    stem = Path(args.stem)
    if not stem.is_absolute():
        stem = HERE / stem
    summary = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in stem.with_suffix(".jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    labels = np.array([r["label"] for r in rows])
    scores = np.array([r["score"] for r in rows], dtype=float)
    orientation = rows[0].get("orientation", "higher_is_synthetic")
    oriented = -scores if orientation == "lower_is_synthetic" else scores
    recomputed = float(roc_auc_score(labels, oriented))
    reported = summary.get("auroc_negated_score", summary.get("auroc"))
    if abs(recomputed - reported) > 1e-9:
        raise SystemExit(f"AUROC mismatch: summary {reported}, recomputed {recomputed}")

    meta = {
        "_meta": {
            "detector": args.name,
            "orientation": orientation,
            "setting": args.setting,
            "n_scored": len(rows),
            "auroc_recomputed": recomputed,
            "source_run": stem.name,
            "configuration": {
                key: summary[key]
                for key in ("observer", "performer", "scorer", "perturber", "n_perturb", "device",
                            "max_len_tokens", "max_tokens", "selection_rule", "seed")
                if key in summary
            },
        }
    }
    out = HERE / "scores" / (args.out_name or (stem.name + ".jsonl"))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as sink:
        sink.write(json.dumps(meta) + "\n")
        for row in rows:
            sink.write(json.dumps(row) + "\n")
    print(f"{out}: {len(rows)} documents, AUROC {recomputed:.4f} ({args.name})")


if __name__ == "__main__":
    main()
