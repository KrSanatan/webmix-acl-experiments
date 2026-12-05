#!/usr/bin/env python3
"""Check the paper's cross-detector CAP table against the CAP output file, cell by cell.

Every number in that table is a rounding of a field in results/cap_cross_detector.json. This reads the
table out of main.tex, reads the JSON, pairs the rows by their AUROC, and reports any cell that does not
round to the value the paper prints. It exits non-zero if anything disagrees, so it can be run before a
zip is built.

    python check_cap_table.py ../../paper/main.tex ../results/cap_cross_detector.json
"""

import json
import re
import sys
from pathlib import Path

COLUMNS = ("auroc_as_reported", "step1_word_count_only_auroc",
           "step2_residualized_on_log_word_count_auroc",
           "step2_rank_residualized_on_log_word_count_auroc",
           "step3_matched_subset.auroc")

# Detector, setting, n, one cell per column above, then the combined "Step 4 / rho" cell, whose two
# halves come from cap_step4_cross.json rather than from cap_cross_detector.json.
CELLS = 3 + len(COLUMNS) + 1

STEP4_COLUMNS = ("step4.pearson_ratio_vs_auroc", "score_to_word_count.spearman")


def get(record, dotted):
    value = record
    for part in dotted.split("."):
        value = value[part]
    return value


def clean(text):
    """Strip the LaTeX a cell uses to print a signed number, leaving '+0.67', '-0.21' or '--'."""
    return text.replace("$", "").replace("~", "").strip()


def main():
    tex = Path(sys.argv[1]).read_text(encoding="utf-8")
    data = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    step4_path = (Path(sys.argv[3]) if len(sys.argv) > 3
                  else Path(sys.argv[2]).with_name("cap_step4_cross.json"))
    step4_data = json.loads(step4_path.read_text(encoding="utf-8"))

    start = tex.index(r"\label{tab:cap_cross}")
    body = tex[start:tex.index(r"\end{tabular}", start)]
    rows = []
    malformed = []
    for line in body.splitlines():
        line = line.strip()
        if not line.endswith(r"\\") or line.startswith("%"):
            continue
        if "textbf" in line or line.startswith(r"\multicolumn"):
            # The header row and the italic group labels carry no numbers to check.
            continue
        cells = [cell.strip() for cell in line[:-2].split("&")]
        if len(cells) != CELLS:
            # Never skip silently: a column added to the table without updating this script used to
            # leave every row unparsed and still print "every cell matches".
            malformed.append((len(cells), line[:60]))
            continue
        rows.append(cells)

    by_auroc = {}
    for record in data["detectors"]:
        by_auroc.setdefault(f"{record['auroc_as_reported']:.3f}", []).append(record)
    step4_by_auroc = {}
    for record in step4_data["detectors"].values():
        step4_by_auroc.setdefault(f"{record['auroc']:.3f}", []).append(record)

    problems = 0
    skipped = []
    step4_checked = 0
    for cells in rows:
        name, setting, n_text, printed = cells[0], cells[1], cells[2], cells[3:-1]
        combined = [half.strip() for half in cells[-1].split("/")]
        if any(cell == "--" for cell in printed):
            # A row for a detector whose per-document scores were not retained, so it carries an
            # AUROC from elsewhere in the paper and no CAP cells for this file to check.
            skipped.append(name)
            continue
        candidates = by_auroc.get(printed[0], [])
        if len(candidates) != 1:
            print(f"NO UNIQUE MATCH for {name!r} at AUROC {printed[0]} "
                  f"({len(candidates)} candidates in the JSON)")
            problems += 1
            continue
        record = candidates[0]
        expected_n = f"{record['n']:,}".replace(",", "{,}")
        if n_text.replace("{,}", ",").replace(",", "") != str(record["n"]):
            print(f"{name}: n is {n_text}, JSON says {expected_n}")
            problems += 1
        for column, text in zip(COLUMNS, printed):
            value = get(record, column)
            if f"{value:.3f}" != clean(text):
                print(f"{name}: {column} prints as {text}, JSON rounds to {value:.3f}")
                problems += 1

        if len(combined) != 2:
            print(f"{name}: the Step 4 cell {cells[-1]!r} is not two halves separated by /")
            problems += 1
            continue
        step4_candidates = step4_by_auroc.get(printed[0], [])
        if len(step4_candidates) != 1:
            print(f"{name}: {len(step4_candidates)} matches at AUROC {printed[0]} in "
                  f"{step4_path.name}, expected exactly one")
            problems += 1
            continue
        step4_record = step4_candidates[0]
        for column, text in zip(STEP4_COLUMNS, combined):
            text = clean(text)
            if text == "--":
                # Step 4 needs per-domain cells, so it is undefined for the in-domain rows.
                continue
            value = get(step4_record, column)
            if f"{value:+.2f}" != text:
                print(f"{name}: {column} prints as {text}, {step4_path.name} rounds to {value:+.2f}")
                problems += 1
            step4_checked += 1

    checked = len(rows) - len(skipped)
    print(f"\n{checked} table rows checked against {len(data['detectors'])} detectors in the JSON, "
          f"{step4_checked} Step 4 halves checked against {len(step4_data['detectors'])} in "
          f"{step4_path.name}")
    for name in skipped:
        print(f"skipped {name}: no CAP cells to check")
    for count, line in malformed:
        print(f"UNPARSED ROW with {count} cells, expected {CELLS}: {line}...")
    if malformed:
        raise SystemExit(f"{len(malformed)} rows of the table could not be parsed; "
                         "this script and the table have drifted apart")
    if not checked:
        raise SystemExit("no rows were checked, so this check proves nothing")
    if problems:
        raise SystemExit(f"{problems} disagreements")
    print("every cell matches")


if __name__ == "__main__":
    main()
