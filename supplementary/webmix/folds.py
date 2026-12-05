"""Fixed, ID-indexed grouped fold manifests, checked on creation AND reuse."""

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .grouping import assert_disjoint
from .io import ValidationError, digest, provenance, text_hash, write_json


def require_binary(y, context="dataset", min_per_class=1):
    y = np.asarray(y)
    if y.ndim != 1 or not np.isin(y, [0, 1]).all():
        raise ValidationError(f"{context}: labels must be a 1D binary array")
    counts = [int(np.sum(y == label)) for label in (0, 1)]
    if min(counts) < min_per_class:
        raise ValidationError(f"{context}: needs >= {min_per_class} rows per class, got {counts}")
    return counts


def validate_assignment(records, grouping, assignment, *, n_splits=5, min_per_class=5):
    records = sorted(records, key=lambda r: r.id)
    ids = [r.id for r in records]
    if len(ids) != len(set(ids)) or set(ids) != set(assignment):
        raise ValidationError("fold manifest IDs must match the evaluated IDs exactly, with no duplicates")
    if any(type(fold) is not int or fold not in range(n_splits) for fold in assignment.values()):
        raise ValidationError("invalid fold number")
    if set(assignment.values()) != set(range(n_splits)):
        raise ValidationError("every fixed fold must be represented")
    checks = []
    for fold in range(n_splits):
        train = [r for r in records if assignment[r.id] != fold]
        test = [r for r in records if assignment[r.id] == fold]
        train_counts = require_binary([r.label for r in train], f"fold {fold} train", min_per_class)
        test_counts = require_binary([r.label for r in test], f"fold {fold} test", min_per_class)
        checks.append({"fold": fold, "train_class_counts": train_counts,
                       "test_class_counts": test_counts,
                       "overlap": assert_disjoint(train, test, grouping)})
    return checks


def fixed_folds(records, grouping, path, *, n_splits=5, seed=42, min_per_class=5):
    records = sorted(records, key=lambda r: r.id)
    require_binary([r.label for r in records], "fold dataset", min_per_class)
    signature_rows = [{"id": r.id, "label": r.label, "component": grouping.groups[r.id],
                       "text_sha256": text_hash(r.text), "length": len(r.text.split())} for r in records]
    signature = digest({"rows": signature_rows, "universe": grouping.fingerprint,
                        "n_splits": n_splits, "seed": seed, "min_per_class": min_per_class})
    path = Path(path)
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("signature_sha256") != signature:
            raise ValidationError(f"stale fold manifest {path}; use a NEW run directory, never silently regenerate")
        rows = manifest.get("rows", [])
        if len(rows) != len({row["id"] for row in rows}):
            raise ValidationError("duplicate ID in stored fold manifest")
        assignment = {row["id"]: row["fold"] for row in rows}
        if [{k: row[k] for k in signature_rows[0]} for row in rows] != signature_rows:
            raise ValidationError("fold manifest row metadata changed")
        if manifest.get("assignment_sha256") != digest(rows):
            raise ValidationError("fold manifest assignment hash mismatch")
    else:
        groups = np.array([grouping.groups[r.id] for r in records])
        if len(set(groups)) < n_splits:
            raise ValidationError(f"need at least {n_splits} independent components")
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        assignment = {}
        y = np.array([r.label for r in records])
        for fold, (_, test) in enumerate(splitter.split(np.zeros((len(y), 1)), y, groups)):
            assignment.update({records[i].id: fold for i in test})
        rows = [{**row, "fold": assignment[row["id"]]} for row in signature_rows]
        manifest = {"format": "webmix-folds-v1", "algorithm": "StratifiedGroupKFold",
                    "n_splits": n_splits, "seed": seed, "min_per_class": min_per_class,
                    "signature_sha256": signature, "assignment_sha256": digest(rows),
                    "universe_sha256": grouping.fingerprint, "rows": rows,
                    "environment": provenance()}
    checks = validate_assignment(records, grouping, assignment, n_splits=n_splits,
                                 min_per_class=min_per_class)
    if not path.exists():
        write_json(path, {**manifest, "checks": checks})
    return assignment, checks