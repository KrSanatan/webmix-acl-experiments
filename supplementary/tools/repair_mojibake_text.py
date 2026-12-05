#!/usr/bin/env python3
"""Repair the cp1252 mojibake that makes 114 released rows fail the strict text reader.

`webmix/io.py` rejects any text containing a C0 or C1 control character other than newline,
carriage return and tab. 114 rows across fourteen released files contain such characters, so
`python -m webmix folds` and `evaluate-cached` abort on the first one and the audit reports each
row as a validation issue. The characters are not content: they are bytes that were decoded with
the wrong codec somewhere upstream of this release, in two patterns.

    Double-encoded UTF-8.  A multi-byte UTF-8 sequence was decoded one byte at a time, so
                           U+2019 (E2 80 99) survives as three characters, 'â' + U+0080 + U+0099.
                           Forty-eight runs are of this kind and all of them decode back to a
                           quotation mark or a dash.
    A single cp1252 byte.  A byte in 0x80-0x9F was decoded as latin-1, so cp1252's bullet (0x95)
                           survives as U+0095 rather than as U+2022. 381 characters are of this
                           kind, across nine code points.

The repair reverses the mis-decoding rather than guessing at intent. Each maximal run of
non-ASCII characters that contains a forbidden character is encoded back to bytes and decoded as
UTF-8; if that succeeds and yields a shorter, control-free string, the run is replaced by it.
Runs that are not valid UTF-8 are handled character by character: a forbidden character in
0x80-0x9F is replaced by the character cp1252 assigns to that byte, and the six code points
cp1252 leaves undefined, plus U+0003, are removed and recorded. Any other forbidden character
aborts the run: nothing is written and the code point is reported.

The released files are never modified. They stay byte-identical so the SHA-256 digests declared
in `data/croissant.json` keep verifying, and the repaired copies go under `derived/`. Three
invariants are checked before anything is written: only the `text` field changes, every repaired
text passes `validate_text`, and the partition of document IDs by normalized text is identical
before and after. That third check is what keeps the evaluation fixed: the components in
`webmix/grouping.py` are built from lineage edges and from which documents share normalized text,
and `webmix/folds.py` assigns folds from the components and the labels alone, so the fold
assignment is unchanged. The manifest's signature and its per-row text hashes do change, because
they are computed from the text that was actually read. No feature value, threshold or AUROC in
the paper depends on these substitutions; what depends on them is whether the driver script runs
at all.

    python tools/repair_mojibake_text.py

`reproduce.sh` runs this before the fold and evaluation steps and points them at the repaired
copies with `--train`, `--master` and `--seed-corpus`. The lineage file, the fourth member of the
universe, has no affected rows.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webmix.io import ValidationError, file_hash, validate_text, write_json, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
RULE = "latin1-utf8-run-decode-then-cp1252-c1-remap-v1"
NON_ASCII_RUN = re.compile(r"[^\x00-\x7f]+")

# Byte a character can have come from: cp1252 for the 26 positions it assigns in 0x80-0x9F,
# latin-1 for everything else. Both directions are needed because the two mojibake patterns in
# this release were produced by different decoders.
TO_BYTE = {}
for _byte in range(0x100):
    try:
        TO_BYTE.setdefault(bytes([_byte]).decode("cp1252"), _byte)
    except UnicodeDecodeError:
        pass
    TO_BYTE.setdefault(bytes([_byte]).decode("latin-1"), _byte)

# What cp1252 assigns to each byte in 0x80-0x9F, keyed by the character a latin-1 decode left behind.
CP1252_C1 = {}
for _byte in range(0x80, 0xA0):
    try:
        CP1252_C1[chr(_byte)] = bytes([_byte]).decode("cp1252")
    except UnicodeDecodeError:
        pass

# Forbidden characters with no printable interpretation, removed rather than replaced. U+0003 is
# the only one that occurs in this release; the other five are the positions cp1252 leaves
# undefined, listed so that a run-decode failure over one of them removes it instead of aborting.
REMOVABLE = {"\x03", "\x81", "\x8d", "\x8f", "\x90", "\x9d"}


def forbidden(character):
    return unicodedata.category(character) in ("Cc", "Cs") and character not in "\n\r\t"


def normalized(text):
    """The grouping key of webmix/io.py, without its validation, so it also applies before repair."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def repair_text(text, substitutions, removals, where):
    """Return the repaired text, recording every change. Raises on anything not covered by the rule."""
    out, position = [], 0
    for match in NON_ASCII_RUN.finditer(text):
        out.append(text[position:match.start()])
        position = match.end()
        run = match.group()
        if not any(forbidden(character) for character in run):
            out.append(run)
            continue
        decoded = None
        if all(character in TO_BYTE for character in run):
            try:
                candidate = bytes(TO_BYTE[character] for character in run).decode("utf-8")
            except UnicodeDecodeError:
                candidate = None
            if (candidate is not None and len(candidate) < len(run)
                    and not any(forbidden(character) for character in candidate)):
                decoded = candidate
        if decoded is not None:
            substitutions[(run, decoded, "utf-8 run decode")] += 1
            out.append(decoded)
            continue
        for character in run:
            if forbidden(character) and character in CP1252_C1:
                substitutions[(character, CP1252_C1[character], "cp1252 byte")] += 1
                out.append(CP1252_C1[character])
            else:
                out.append(character)  # anything still forbidden is decided by the pass below
    out.append(text[position:])
    kept = []
    for character in "".join(out):
        if not forbidden(character):
            kept.append(character)
        elif character in REMOVABLE:
            removals.append({"location": where, "code_point": f"U+{ord(character):04X}"})
        else:
            raise ValidationError(f"{where}: no rule for U+{ord(character):04X}; nothing written")
    return validate_text("".join(kept))


def repair_file(path, substitutions, removals):
    """Return (released rows, repaired rows, repaired row count) for one file."""
    original, repaired_rows, changed = [], [], 0
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                raise ValidationError(f"{path.name}:{line_number}: blank JSONL row")
            row = json.loads(line)
            original.append(row)
            text = row.get("text")
            if isinstance(text, str) and any(forbidden(character) for character in text):
                where = f"{path.relative_to(ROOT).as_posix()}:{line_number}"
                repaired = repair_text(text, substitutions, removals, where)
                repaired_rows.append(dict(row, text=repaired, webmix_text_repair_rule=RULE))
                changed += 1
            else:
                repaired_rows.append(row)
    return original, repaired_rows, changed


def partition(rows_by_file):
    """IDs grouped by normalized text, which is what webmix/grouping.py merges on."""
    groups = {}
    for rows in rows_by_file.values():
        for row in rows:
            identifier, text = row.get("id"), row.get("text")
            if not isinstance(identifier, str) or not isinstance(text, str):
                continue
            groups.setdefault(normalized(text), set()).add(identifier)
    return sorted(sorted(group) for group in groups.values())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="derived/text_repair")
    args = parser.parse_args(argv)
    output_dir = (ROOT / args.output_dir).resolve()
    if not output_dir.is_relative_to((ROOT / "derived").resolve()):
        raise ValidationError("the repaired copies must stay under derived/")

    substitutions, removals = Counter(), []
    before, after, report = {}, {}, []
    for path in sorted((ROOT / args.data_dir).rglob("*.jsonl")):
        digest = file_hash(path)
        original, rows, changed = repair_file(path, substitutions, removals)
        if not changed:
            continue
        if len(original) != len(rows):
            raise ValidationError(f"{path.name}: repaired row count differs from the released file")
        for old, new in zip(original, rows):
            if {k: v for k, v in new.items() if k not in ("text", "webmix_text_repair_rule")} != \
                    {k: v for k, v in old.items() if k != "text"}:
                raise ValidationError(f"{path.name}: the repair changed a field other than text")
        before[path] = original
        after[path] = rows
        report.append({"released_file": path.relative_to(ROOT).as_posix(),
                       "released_sha256": digest, "rows": len(rows), "rows_repaired": changed})

    if not report:
        print("no forbidden characters found; nothing to repair")
        return 0
    if partition(before) != partition(after):
        raise ValidationError("the repair changed which documents share identical text; "
                              "nothing written")

    for entry in report:
        path = ROOT / entry["released_file"]
        destination = output_dir / path.relative_to(ROOT / args.data_dir)
        write_jsonl(destination, after[path])
        if file_hash(path) != entry["released_sha256"]:
            raise ValidationError("a released input file changed; this tool must never write to data/")
        entry["repaired_copy"] = destination.relative_to(ROOT).as_posix()
        entry["repaired_sha256"] = file_hash(destination)
        print(f"{entry['released_file']}: repaired {entry['rows_repaired']} rows "
              f"-> {entry['repaired_copy']}")

    table = [{"from": source.encode("unicode_escape").decode("ascii"), "to": target,
              "to_code_points": [f"U+{ord(character):04X}" for character in target],
              "how": how, "occurrences": count}
             for (source, target, how), count in sorted(substitutions.items(),
                                                        key=lambda item: (-item[1], item[0][0]))]
    write_json(output_dir / "text_repair_report.json", {
        "purpose": "Make the released text pass the strict reader in webmix/io.py without "
                   "modifying a released file.",
        "repair_rule": RULE,
        "files": report,
        "substitutions": table,
        "characters_substituted": sum(entry["occurrences"] for entry in table),
        "characters_removed": removals,
        "released_files_modified": False,
        "checks": ["only the text field differs from the released row",
                   "every repaired text passes webmix.io.validate_text",
                   "the partition of document IDs by normalized text is unchanged, so the "
                   "components and the fold assignment are unchanged; the fold manifest's "
                   "signature and per-row text hashes are computed from the repaired text",
                   "each released file's SHA-256 is re-read after writing and must match"],
        "limitation": "The substitutions reverse a byte-level mis-decode; they are not read from a "
                      "generation log. Text that was edited after the mis-decode would be repaired "
                      "to the wrong character, which is why every substitution is listed here "
                      "rather than summarized.",
    })
    print(f"{sum(entry['rows_repaired'] for entry in report)} rows repaired, "
          f"{sum(entry['occurrences'] for entry in table)} characters substituted, "
          f"{len(removals)} removed -> "
          f"{(output_dir / 'text_repair_report.json').relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
