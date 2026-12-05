"""Connected components of exact normalized text and observed/inferred lineage.

This does NOT detect semantic/near duplicates or guarantee absence of leakage.
Unknown ancestors remain graph nodes, so siblings with a missing parent still join.
"""

from collections import defaultdict
from dataclasses import dataclass
import re

from .io import NORMALIZATION, ValidationError, digest, text_hash

GROUP_VERSION = "exact-and-lineage-components-v2"
# Recognized source-ID conventions only; do not split arbitrary IDs on underscores.
# agnews/ag_news are deliberately aliased, conservatively over-grouping those IDs.
_SEED = re.compile(r"^(?:syn_)?(c4|imdb|dbpedia|ag_news|agnews|amazon|amazon_reviews)_(\d+)(?:_|$)")


def inferred_seed_id(identifier):
    # GPT IDs encode position in a shuffled human file, NOT its source ID.
    # Verified source links for these IDs are supplied by data/lineage/ood_lineage.jsonl.
    if re.search(r"_gpt-4o(?:-mini)?$", identifier):
        return None
    match = _SEED.match(identifier)
    if not match:
        return None
    source = {"agnews": "ag_news", "amazon_reviews": "amazon"}.get(match.group(1), match.group(1))
    return f"{source}_{match.group(2)}"


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, node):
        self.parent.setdefault(node, node)
        root = node
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[node] != node:
            node, self.parent[node] = self.parent[node], root
        return root

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


@dataclass
class Grouping:
    groups: dict
    report: dict
    fingerprint: str


def build_components(records, *, strict=True, additional_texts=()):
    """Build over master + seed + evaluated records, NOT merely evaluated rows.

    additional_texts preserves raw edges when evaluating a stripped variant.
    File views of one ID may differ in non-identity metadata; all lineage edges count.
    """
    records, additional_texts = list(records), list(additional_texts)
    uf, by_id, by_text = UnionFind(), defaultdict(list), defaultdict(list)
    ids = {r.id for r in records}
    missing, inferred, no_lineage, edges = set(), set(), set(), set()
    for record in records:
        uf.find(record.id)
        by_id[record.id].append(record)
        by_text[text_hash(record.text)].append(record)
        targets = []
        for key in ("seed_id", "parent_id", "original_id"):
            target = record.metadata.get(key)
            if target is not None:
                targets.append(target)
                edges.add((record.id, key, target))
                if target not in ids:
                    missing.add((record.id, key, target))
        seed = inferred_seed_id(record.id)
        if seed and seed != record.id:
            targets.append(seed)
            inferred.add((record.id, seed))
            edges.add((record.id, "id_inferred", seed))
        prompt = record.metadata.get("prompt")
        if record.metadata.get("generation_type") == "original" and isinstance(prompt, str) and prompt.strip():
            target = "prompt:" + text_hash(prompt)
            targets.append(target)
            edges.add((record.id, "shared_original_prompt", target))
        if record.label == 1 and not targets:
            no_lineage.add(record.id)
        for target in targets:
            uf.union(record.id, target)
    duplicate_conflicts, id_conflicts = [], []
    for identifier, views in sorted(by_id.items()):
        if len({(text_hash(r.text), r.label) for r in views}) > 1:
            id_conflicts.append(identifier)
    for text, views in sorted(by_text.items()):
        members = sorted({r.id for r in views})
        for member in members[1:]:
            uf.union(members[0], member)
        if len({r.label for r in views}) > 1:
            duplicate_conflicts.append({"text_sha256": text, "ids": members})
    # Add raw/derived equivalences without treating a deliberate text ablation as an ID conflict.
    extra_by_text = defaultdict(set)
    for record in [*records, *additional_texts]:
        if record.id in ids:
            extra_by_text[text_hash(record.text)].add(record.id)
    for members in extra_by_text.values():
        members = sorted(members)
        for member in members[1:]:
            uf.union(members[0], member)
    groups = {identifier: uf.find(identifier) for identifier in sorted(ids)}
    report = {"version": GROUP_VERSION, "normalization": NORMALIZATION,
              "n_records": len(records), "n_unique_ids": len(ids),
              "n_components": len(set(groups.values())),
              "missing_references": [{"id": i, "field": k, "target": t} for i, k, t in sorted(missing)],
              "missing_parent_count": sum(k == "parent_id" for _, k, _ in missing),
              "inferred_lineage_edges": len(inferred),
              "synthetic_ids_without_known_lineage": sorted(no_lineage),
              "id_conflicts": id_conflicts, "inconsistent_duplicate_labels": duplicate_conflicts,
              "duplicate_text_groups": [{"text_sha256": h, "ids": sorted({r.id for r in v})}
                                        for h, v in sorted(by_text.items()) if len({r.id for r in v}) > 1],
              "limitation": "Exact normalized text and known/inferred lineage only; no near-duplicate or leakage-free guarantee."}
    if strict and (id_conflicts or duplicate_conflicts):
        raise ValidationError(f"ambiguous universe: {len(id_conflicts)} ID conflicts, "
                              f"{len(duplicate_conflicts)} inconsistent duplicate labels; run audit")
    fingerprint = digest({"version": GROUP_VERSION, "normalization": NORMALIZATION,
                          "records": sorted({(r.id, r.label, text_hash(r.text)) for r in records}),
                          "edges": sorted(edges), "groups": groups,
                          "additional_texts": sorted({(r.id, text_hash(r.text)) for r in additional_texts})})
    return Grouping(groups, report, fingerprint)


def split_overlap(left, right, grouping):
    a, b = {r.id for r in left}, {r.id for r in right}
    ga, gb = {grouping.groups[i] for i in a}, {grouping.groups[i] for i in b}
    ta, tb = {text_hash(r.text) for r in left}, {text_hash(r.text) for r in right}
    return {"ids": sorted(a & b), "components": sorted(ga & gb),
            "normalized_text_sha256": sorted(ta & tb)}


def assert_disjoint(left, right, grouping):
    overlap = split_overlap(left, right, grouping)
    if any(overlap.values()):
        raise ValidationError("split overlap: " + str({k: len(v) for k, v in overlap.items()}))
    return overlap