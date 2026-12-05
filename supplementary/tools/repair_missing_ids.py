#!/usr/bin/env python3
"""Recover the document IDs missing from the two multi-generator OOD files.

The released `data/ood_v2/ood_multigen_llama8b.jsonl` (799 rows) and
`data/ood_v2/ood_multigen_qwen3b.jsonl` (800 rows) carry no `id` field. They do carry
`original_id`, `domain`, `source_model`, `word_count`, `label` and `is_synthetic`, and every
row is synthetic, so on their own they cannot be joined to anything by ID and
`python -m webmix audit` reports each row as a validation issue.

The IDs are recoverable without inventing anything. Each of these rows is an exact text
duplicate of a synthetic row in the corresponding canonical file:

    ood_multigen_llama8b.jsonl -> synthetic half of ood_eval_llama8b.jsonl
    ood_multigen_qwen3b.jsonl  -> synthetic half of ood_eval_qwen3b.jsonl

This script matches on the exact text, checks that the canonical ID begins with the row's
own `original_id` and that `domain` agrees, and writes a repaired view under `derived/`.
The released files are never modified: they stay byte-identical so the SHA-256 digests
declared in `croissant.json` keep verifying. The repair fails closed. If any row has no
match, more than one match, or a disagreeing domain or `original_id`, nothing is written.

    python tools/repair_missing_ids.py

Reading of the result: the two multigen files are redundant views, not extra data. Prefer
`ood_eval_llama8b.jsonl` and `ood_eval_qwen3b.jsonl`, which carry IDs, the human halves and
`prompt_type`. The repaired view exists so that anything already written against the multigen
file names can be joined by ID.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webmix.io import ValidationError, file_hash, write_json, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
PAIRS = [("data/ood_v2/ood_multigen_llama8b.jsonl", "data/ood_v2/ood_eval_llama8b.jsonl"),
         ("data/ood_v2/ood_multigen_qwen3b.jsonl", "data/ood_v2/ood_eval_qwen3b.jsonl")]
RULE = "exact-text-match-to-canonical-ood-eval-file-v1"


def rows_of(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def synthetic(row):
    value = row.get("is_synthetic")
    if value in (True, 1, "True", "true", "1"):
        return True
    if value in (False, 0, "False", "false", "0"):
        return False
    raise ValidationError(f"row {row.get('id') or row.get('original_id')} has an unusable is_synthetic value")


def text_key(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def repair(broken_path, canonical_path):
    broken, canonical = rows_of(broken_path), rows_of(canonical_path)
    index = {}
    for row in canonical:
        if not synthetic(row):
            continue
        key = text_key(row["text"])
        if key in index:
            raise ValidationError(f"{canonical_path.name}: duplicate synthetic text makes the ID ambiguous")
        index[key] = row
    repaired = []
    for position, row in enumerate(broken, 1):
        if "id" in row:
            raise ValidationError(f"{broken_path.name}:{position} already has an id; nothing to repair")
        match = index.get(text_key(row["text"]))
        if match is None:
            raise ValidationError(f"{broken_path.name}:{position} has no exact text match in {canonical_path.name}")
        if not match["id"].startswith(row["original_id"]):
            raise ValidationError(f"{broken_path.name}:{position} recovered id {match['id']} does not extend "
                                  f"its own original_id {row['original_id']}")
        if match.get("domain") != row.get("domain"):
            raise ValidationError(f"{broken_path.name}:{position} domain disagrees with the canonical row")
        if synthetic(match) is not synthetic(row):
            raise ValidationError(f"{broken_path.name}:{position} label disagrees with the canonical row")
        repaired.append(dict(row, id=match["id"], webmix_id_recovery_rule=RULE,
                             webmix_id_recovered_from=canonical_path.relative_to(ROOT).as_posix()))
    if len({row["id"] for row in repaired}) != len(repaired):
        raise ValidationError(f"{broken_path.name}: recovered IDs are not unique")
    return repaired


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", default="derived/ood_v2_ids")
    args = parser.parse_args(argv)
    output_dir = (ROOT / args.output_dir).resolve()
    if not output_dir.is_relative_to((ROOT / "derived").resolve()):
        raise ValidationError("the repaired view must stay under derived/")

    report = []
    for broken_name, canonical_name in PAIRS:
        broken_path, canonical_path = ROOT / broken_name, ROOT / canonical_name
        before = file_hash(broken_path)
        repaired = repair(broken_path, canonical_path)
        destination = output_dir / broken_path.name
        write_jsonl(destination, repaired)
        if file_hash(broken_path) != before:
            raise ValidationError("the released input file changed; this tool must never write to data/")
        report.append({
            "released_file": broken_name, "released_sha256": before,
            "canonical_source": canonical_name, "canonical_sha256": file_hash(canonical_path),
            "repaired_view": destination.relative_to(ROOT).as_posix(),
            "repaired_sha256": file_hash(destination), "rows": len(repaired),
            "recovery_rule": RULE,
            "checks": ["every row matched exactly one canonical synthetic text",
                       "recovered id starts with the row's own original_id",
                       "domain and label agree with the canonical row",
                       "recovered ids are unique within the file"],
        })
        print(f"{broken_name}: recovered {len(repaired)} ids -> {report[-1]['repaired_view']}")

    write_json(output_dir / "id_recovery_report.json", {
        "purpose": "Restore joinable document IDs to the two multi-generator OOD files without touching them.",
        "files": report,
        "released_files_modified": False,
        "note": "These two files duplicate the synthetic halves of the canonical ood_eval files, which already "
                "carry IDs, the human halves and prompt_type. Prefer the canonical files for new work.",
        "limitation": "IDs are recovered by exact text match, not from generation logs. Rows whose text was "
                      "edited after generation would not match and would abort the repair rather than be guessed.",
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
