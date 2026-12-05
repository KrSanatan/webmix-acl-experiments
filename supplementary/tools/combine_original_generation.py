#!/usr/bin/env python3
"""Build the file the zero-shot runners score on the reversed-length split.

The per-document runners read one JSONL file with id, text, a label and a domain. The split ships as
two files, so this concatenates data/original_generation/original_gen_human.jsonl and
original_gen_synthetic.jsonl in that order, keeps id, text and is_synthetic, and writes each row's
category as domain. The text is not changed. Rows are written with json.dumps defaults, which escape
non-ASCII characters, so the three human rows that contain U+0085 stay on one physical line for
readers that split lines on it.

    python tools/combine_original_generation.py

Writes derived/original_generation/original_gen_combined.jsonl, 787 rows.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("data/original_generation/original_gen_human.jsonl",
           "data/original_generation/original_gen_synthetic.jsonl")
OUT = ROOT / "derived" / "original_generation" / "original_gen_combined.jsonl"


def rows(relative):
    # Split on newline only: str.splitlines() would also break at U+0085 inside a document.
    for line in (ROOT / relative).read_text(encoding="utf-8").split("\n"):
        if line.strip():
            yield json.loads(line)


def main():
    out = []
    for relative in SOURCES:
        for row in rows(relative):
            out.append({"id": row["id"], "text": row["text"], "is_synthetic": bool(row["is_synthetic"]),
                        "domain": row.get("category", "")})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(row) + "\n" for row in out), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(out)} rows, "
          f"{sum(r['is_synthetic'] for r in out)} synthetic")


if __name__ == "__main__":
    main()
