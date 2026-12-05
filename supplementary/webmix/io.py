"""Strict data IO and content-addressed provenance. No original scripts imported."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import tempfile
import unicodedata

from . import __version__


class ValidationError(ValueError):
    """Invalid data, ambiguous identities, scores, or experimental split."""


def parse_label(value):
    if type(value) is bool:
        return int(value)
    if type(value) is int and value in (0, 1):
        return value
    if type(value) is str and value in ("True", "False", "0", "1"):
        return {"True": 1, "False": 0, "0": 0, "1": 1}[value]
    raise ValidationError(f"label must be bool, integer 0/1, or exact True/False/0/1 string; got {value!r}")


def validate_id(value, field_name="id"):
    if (not isinstance(value, str) or not value or
            any(c.isspace() or unicodedata.category(c).startswith("C") for c in value)):
        raise ValidationError(f"{field_name} must be a nonempty string without whitespace/control characters")
    return value


def validate_text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValidationError("text must be a nonempty, non-whitespace string")
    if any(unicodedata.category(c) in ("Cc", "Cs") and c not in "\n\r\t" for c in value):
        raise ValidationError("text contains forbidden control characters or unpaired surrogates")
    return value


NORMALIZATION = "nfkc-casefold-whitespace-v1"


def normalize_text(text):
    normalized = " ".join(unicodedata.normalize("NFKC", validate_text(text)).casefold().split())
    if not normalized:
        raise ValidationError("text is empty after normalization")
    return normalized


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def text_hash(text):
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


@dataclass(frozen=True)
class Record:
    id: str
    text: str
    label: int
    metadata: dict = field(default_factory=dict, compare=False)

    @classmethod
    def from_dict(cls, row):
        if not isinstance(row, dict):
            raise ValidationError("each row must be a JSON object")
        identifier = validate_id(row.get("id"))
        text = validate_text(row.get("text"))
        if "is_synthetic" not in row:
            raise ValidationError("missing is_synthetic label (no implicit label fallback)")
        label = parse_label(row["is_synthetic"])
        if "label" in row and parse_label(row["label"]) != label:
            raise ValidationError("label and is_synthetic disagree")
        for key in ("seed_id", "parent_id", "original_id"):
            if row.get(key) is not None:
                validate_id(row[key], key)
        return cls(identifier, text, label, dict(row))

    def to_dict(self):
        # Keep original raw label representation and all metadata in derived data.
        return {**self.metadata, "id": self.id, "text": self.text,
                "is_synthetic": self.metadata.get("is_synthetic", bool(self.label))}


def read_records(path, *, collect_errors=False):
    records, errors, seen = [], [], set()
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                if not line.strip():
                    raise ValidationError("blank JSONL row")
                record = Record.from_dict(json.loads(line))
                if record.id in seen:
                    raise ValidationError(f"duplicate ID within file: {record.id}")
                seen.add(record.id)
                records.append(record)
            except (ValueError, TypeError) as exc:
                issue = {"line": line_number, "error": str(exc)}
                if not collect_errors:
                    raise ValidationError(f"{path}:{line_number}: {exc}") from exc
                errors.append(issue)
    if not records and not collect_errors:
        raise ValidationError(f"no valid records in {path}")
    return (records, errors) if collect_errors else records


def merge_records(*collections):
    """Merge file views of the same IDs; conflicting identities are never overwritten."""
    out = {}
    for records in collections:
        for record in records:
            previous = out.get(record.id)
            if previous and (previous.label != record.label or
                             normalize_text(previous.text) != normalize_text(record.text)):
                raise ValidationError(f"conflicting text/label for ID {record.id}")
            if previous:
                for key in ("seed_id", "parent_id", "original_id"):
                    if (previous.metadata.get(key) is not None and record.metadata.get(key) is not None
                            and previous.metadata[key] != record.metadata[key]):
                        raise ValidationError(f"conflicting {key} for ID {record.id}")
                metadata = {**record.metadata, **previous.metadata}
                for key in ("seed_id", "parent_id", "original_id"):
                    if metadata.get(key) is None and record.metadata.get(key) is not None:
                        metadata[key] = record.metadata[key]
                out[record.id] = Record(previous.id, previous.text, previous.label, metadata)
            else:
                out[record.id] = record
    return [out[key] for key in sorted(out)]


def write_json(path, value):
    _atomic_write(path, json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False,
                                  allow_nan=False) + "\n")


def write_jsonl(path, rows):
    _atomic_write(path, "".join(json.dumps(row, sort_keys=True, ensure_ascii=False,
                                          allow_nan=False) + "\n" for row in rows))


def _atomic_write(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(content)
        os.replace(tmp, path)
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink()


def provenance(paths=()):
    package = Path(__file__).parent
    code = {p.name: file_hash(p) for p in sorted(package.glob("*.py"))}
    versions = {}
    for name in ("numpy", "scipy", "scikit-learn", "xgboost-cpu", "xgboost", "joblib", "threadpoolctl"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return {"webmix_version": __version__, "python": platform.python_version(),
            "platform": platform.platform(), "dependencies": versions,
            "source_sha256": digest(code), "source_files_sha256": code,
            "inputs_sha256": {portable_path(p): file_hash(p) for p in sorted(set(map(Path, paths)))},
            "thread_environment": {k: os.environ.get(k) for k in
                                   ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}


def portable_path(path):
    """Package-relative provenance; external inputs get a basename, never a host identity."""
    path = Path(path).resolve()
    root = Path(__file__).resolve().parents[1]
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else f"external/{path.name}"