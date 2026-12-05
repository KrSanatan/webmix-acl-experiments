"""Conservative, explicit reasoning-tag ablation; malformed input is preserved."""

import re
from dataclasses import replace

from .io import validate_text

STRIP_VERSION = "balanced-think-v1"
_START = re.compile(r"<\s*/?\s*think\b", re.IGNORECASE)
_TAG = re.compile(r"<\s*(/?)\s*think\s*>", re.IGNORECASE)


def strip_think(text):
    """Return (derived text, status). Never guess around malformed/nested tags."""
    validate_text(text)
    starts = list(_START.finditer(text))
    if not starts:
        return text, "no_tags"
    tags = list(_TAG.finditer(text))
    if [m.start() for m in starts] != [m.start() for m in tags]:
        return text, "malformed_preserved"
    cursor, inside, pieces = 0, False, []
    for tag in tags:
        closing = bool(tag.group(1))
        if closing:
            if not inside:
                return text, "malformed_preserved"
            cursor, inside = tag.end(), False
        else:
            if inside:
                return text, "malformed_preserved"
            pieces.append(text[cursor:tag.start()])
            inside = True
    if inside:
        return text, "malformed_preserved"
    pieces.append(text[cursor:])
    # A space prevents token concatenation across removed blocks.
    derived = " ".join(pieces).strip()
    if not derived:
        return text, "empty_answer_preserved"
    return derived, "stripped"


def transform_records(records, variant="raw"):
    if variant not in ("raw", "r1-stripped"):
        raise ValueError(f"unknown text variant: {variant}")
    if variant == "raw":
        return list(records)
    out = []
    for record in records:
        text, status = strip_think(record.text)
        metadata = {**record.metadata, "webmix_text_variant": variant,
                    "webmix_strip_version": STRIP_VERSION, "webmix_strip_status": status}
        out.append(replace(record, text=text, metadata=metadata))
    return out