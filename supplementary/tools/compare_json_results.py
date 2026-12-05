#!/usr/bin/env python3
"""Compare regenerated result files with the shipped ones, field by field.

    python tools/compare_json_results.py experiments/results_shipped experiments/results

Numbers are compared to a relative tolerance of 1e-9. Fields that record where or on what a file was
produced (paths, digests of input paths, platform, Python version, timestamps) are reported
separately, because a run on another machine or from another directory changes them without changing
any result. Exits non-zero if any other field differs.
"""
import json
import math
import sys
from pathlib import Path

METADATA_HINTS = ("path", "source", "file", "input", "platform", "python", "environment", "generated",
                  "time", "host", "command", "sha", "digest")


def walk(old, new, where, out):
    if isinstance(old, dict) and isinstance(new, dict):
        for key in sorted(set(old) | set(new), key=str):
            if key not in old or key not in new:
                out.append((f"{where}/{key}", "present in only one file"))
            else:
                walk(old[key], new[key], f"{where}/{key}", out)
    elif isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            out.append((where, f"length {len(old)} against {len(new)}"))
            return
        for i, (a, b) in enumerate(zip(old, new)):
            walk(a, b, f"{where}[{i}]", out)
    elif isinstance(old, (int, float)) and isinstance(new, (int, float)) and not isinstance(old, bool):
        if not math.isclose(float(old), float(new), rel_tol=1e-9, abs_tol=1e-12):
            out.append((where, f"{old} against {new}"))
    elif old != new:
        out.append((where, f"{str(old)[:80]!r} against {str(new)[:80]!r}"))


def main():
    shipped, regenerated = Path(sys.argv[1]), Path(sys.argv[2])
    failures = 0
    for old_path in sorted(shipped.glob("*.json")):
        new_path = regenerated / old_path.name
        if not new_path.exists():
            continue
        differences = []
        walk(json.loads(old_path.read_text()), json.loads(new_path.read_text()), "", differences)
        real = [d for d in differences if not any(h in d[0].lower() for h in METADATA_HINTS)]
        status = "identical" if not differences else ("metadata only" if not real else "DIFFERS")
        print(f"{old_path.name:40s} {status}"
              + (f"  ({len(differences) - len(real)} metadata fields)" if differences and not real else ""))
        for where, what in real[:10]:
            print(f"    {where}: {what}")
        failures += bool(real)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
