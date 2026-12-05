"""Read-only audit of supplied inputs; all ablations are separate derived files."""

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import re

from .grouping import build_components, split_overlap
from .io import NORMALIZATION, file_hash, portable_path, provenance, read_records, text_hash, write_json, write_jsonl
from .text import STRIP_VERSION, strip_think, transform_records

METADATA = ("generation", "model", "source_model", "seed_id", "parent_id", "domain", "split")


def _coverage(records, field):
    return dict(sorted(Counter(str(r.metadata.get(field, "<missing>")) for r in records).items()))


def _summary(records):
    texts = defaultdict(list)
    for record in records:
        texts[text_hash(record.text)].append(record.id)
    duplicates = [{"text_sha256": h, "ids": sorted(ids)} for h, ids in sorted(texts.items()) if len(ids) > 1]
    lengths = sorted(len(r.text.split()) for r in records)
    return {"valid_records": len(records), "unique_ids": len({r.id for r in records}),
            "class_counts": {"human": sum(r.label == 0 for r in records),
                             "synthetic": sum(r.label == 1 for r in records)},
            "raw_label_representations": dict(sorted(Counter(
                f"{type(r.metadata['is_synthetic']).__name__}:{r.metadata['is_synthetic']}" for r in records).items())),
            "generation_coverage": _coverage(records, "generation"),
            "synthetic_depth_counts": dict(sorted(Counter(str(r.metadata.get("generation", "<missing>"))
                                                          for r in records if r.label == 1).items())),
            "duplicate_excess_by_class": {str(label): sum(max(0, n - 1) for n in Counter(
                text_hash(r.text) for r in records if r.label == label).values()) for label in (0, 1)},
            "stored_word_count_mismatch_ids": sorted(r.id for r in records
                if "word_count" in r.metadata and r.metadata["word_count"] != len(r.text.split())),
            "model_coverage": _coverage(records, "model"),
            "source_model_coverage": _coverage(records, "source_model"),
            "generation_model_label_coverage": dict(sorted(Counter(
                f"generation={r.metadata.get('generation', '<missing>')}|"
                f"model={r.metadata.get('model', r.metadata.get('source_model', '<missing>'))}|label={r.label}"
                for r in records).items())),
            "metadata_missing": {key: sum(r.metadata.get(key) is None for r in records) for key in METADATA},
            "model_and_source_model_both_missing": sum(r.metadata.get("model") is None and
                                                       r.metadata.get("source_model") is None for r in records),
            "length_whitespace_words": {"min": lengths[0] if lengths else None,
                                        "max": lengths[-1] if lengths else None},
            "duplicate_text": {"group_count": len(duplicates),
                               "redundant_rows": sum(len(v["ids"]) - 1 for v in duplicates), "groups": duplicates}}


def _controlled_metadata(path, records):
    match = re.fullmatch(r"webmix_collapse_(clean|\d+pct)\.jsonl", path.name)
    if not match:
        return None
    token = match.group(1)
    nominal = 0.0 if token == "clean" else int(token[:-3]) / 100
    expected_split = "clean_reference" if token == "clean" else "contamination_" + token
    return {"nominal_fraction_from_filename": nominal,
            "actual_fraction_from_valid_labels": sum(r.label for r in records) / len(records) if records else None,
            "split_metadata_mismatch_ids": sorted(r.id for r in records if r.metadata.get("split") != expected_split),
            "contamination_metadata_mismatch_ids": sorted(r.id for r in records
                                                          if r.metadata.get("contamination_level") != nominal),
            "interpretation": "File membership and actual labels are authoritative; row split metadata is not."}


def audit(data_dir, output, derived_dir):
    data_dir, output, derived_dir = map(Path, (data_dir, output, derived_dir))
    paths = sorted(data_dir.rglob("*.jsonl"))
    if not paths:
        from .io import ValidationError
        raise ValidationError(f"no JSONL input under {data_dir}")
    datasets, summaries, derived = {}, {}, {}
    for path in paths:
        key = path.relative_to(data_dir).as_posix()
        records, errors = read_records(path, collect_errors=True)
        datasets[key] = records
        summaries[key] = {**_summary(records), "sha256": file_hash(path),
                          "row_count": len(records) + len(errors), "invalid_rows": errors,
                          "controlled_metadata": _controlled_metadata(path, records)}
        selected = []
        for record in records:
            model = str(record.metadata.get("model", record.metadata.get("source_model", "")))
            if re.search(r"(?:deepseek.*r1|\br1\b)", model, re.IGNORECASE) or strip_think(record.text)[1] != "no_tags":
                selected.append(record)
        if selected:
            raw_path, stripped_path = derived_dir / "raw" / key, derived_dir / "stripped" / key
            transformed = transform_records(selected, "r1-stripped")
            write_jsonl(raw_path, (r.to_dict() for r in selected))
            write_jsonl(stripped_path, (r.to_dict() for r in transformed))
            derived[key] = {"selection": "R1 model metadata OR any think-tag marker; no model inferred from text",
                            "selected_records": len(selected), "source_sha256": file_hash(path),
                            "raw_file": portable_path(raw_path), "raw_sha256": file_hash(raw_path),
                            "stripped_file": portable_path(stripped_path), "stripped_sha256": file_hash(stripped_path),
                            "strip_status": dict(Counter(r.metadata["webmix_strip_status"] for r in transformed)),
                            "raw_summary": _summary(selected), "stripped_summary": _summary(transformed),
                            "rows": [{"id": a.id, "status": b.metadata["webmix_strip_status"],
                                      "raw_text_sha256": text_hash(a.text), "stripped_text_sha256": text_hash(b.text),
                                      "raw_length": len(a.text.split()), "stripped_length": len(b.text.split())}
                                     for a, b in zip(selected, transformed)]}
    all_records = [record for records in datasets.values() for record in records]
    grouping = build_components(all_records, strict=False)
    overlaps = {}
    for left, right in combinations(sorted(datasets), 2):
        overlap = split_overlap(datasets[left], datasets[right], grouping)
        overlaps[f"{left} :: {right}"] = {"counts": {k: len(v) for k, v in overlap.items()}, **overlap}
    result = {"format": "webmix-audit-v1", "normalization": NORMALIZATION,
              "datasets": summaries, "lineage_universe": "all valid input rows, including master and seed if present",
              "master_present": any(k.endswith("webmix_collapse_v5_master.jsonl") for k in datasets),
              "seed_present": any(k.endswith("seed_corpus.jsonl") for k in datasets),
              "grouping": grouping.report, "split_overlap": overlaps,
              "r1_ablation": {"version": STRIP_VERSION, "datasets": derived,
                              "policy": "Only balanced nonnested blocks stripped; malformed/empty-answer cases preserved. Originals untouched."},
              "validation_issue_count": sum(len(v["invalid_rows"]) for v in summaries.values()) +
                                        len(grouping.report["id_conflicts"]) +
                                        len(grouping.report["inconsistent_duplicate_labels"]),
              "limitations": ["Invalid rows are reported, not silently repaired or assigned IDs.",
                              "Overlaps across archive/benchmark views may be intentional; they are not independent splits.",
                              "Cross-file ID collisions can over-connect the global audit graph; evaluations fail on identity conflicts.",
                              "No semantic/near-duplicate or leakage-free guarantee. Missing lineage remains unknown."],
              "environment": provenance(paths)}
    write_json(output, result)
    return result