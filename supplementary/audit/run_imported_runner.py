#!/usr/bin/env python3
"""Run an imported audit runner in the directory layout it was written against.

Why this exists. The runners under `audit/scripts/` are the scripts as they were used
in the original experiments, imported byte-identically apart from sanitization of comments so that
`historical/provenance.json` can vouch for them. Several of them hardcode the working layout of
the original tree: they read the feature caches from `experiments/results/signal*.jsonl` and write
their output under `experiments/results/` or `runs/`. In this artifact
the caches live under `historical/experiments/results/`, so those scripts cannot run from the
repository root, and editing them would break the digests that make them auditable.

This wrapper builds a scratch working directory that presents the layout they expect, using
symlinks for inputs so nothing is copied and no input can be written through, runs the script
there, and reports every file it produced.

    python audit/run_imported_runner.py audit/scripts/stratified_oof.py
    python audit/run_imported_runner.py audit/scripts/contamination_robustness.py
    python audit/run_imported_runner.py audit/scripts/r1_bootstrap_ci.py
    python audit/run_imported_runner.py --keep audit/scripts/r1_corrected_scale.py

Anything after the script path is passed through to the script unchanged.

It also pins PYTHONHASHSEED in the child process, which one of the runners needs. `stratified_oof.py`
intersects the five feature caches into a `set` of identifiers and builds its table by iterating that
set, so the row order of the table depends on Python's per-process string hash randomization. Row
order changes which groups GroupKFold puts in which fold and which rows XGBoost's `subsample` draw
takes, so the script returns a slightly different answer on every run: over five runs on one machine
its pooled out-of-fold AUROC ranged from 0.9884 to 0.9887, and its 5%-contamination cell, which rests
on 10 synthetic documents, ranged from 0.9702 to 0.9885. With the seed pinned the runs are identical.
The script cannot be edited without breaking the digest that makes it auditable, so the fix is here.
Pass `--hash-seed random` to reproduce the variation instead of suppressing it.

The scripts written for the audit (`ablation_grouped.py`, `duplicate_text_leakage.py`,
`ood_bootstrap_ci.py`, `corpus_depth_stats.py`) take proper arguments and run from the repository
root, so they do not need this.

Limitations:

1. Inputs are symlinked, so a runner that opened a data file for writing would fail rather than
   corrupt it. None of the packaged runners do; the failure mode is deliberate.
2. The scratch directory is deleted afterwards unless `--keep` is given. Outputs are copied out
   first, into `audit/results/imported_runs/<script name>/`.
3. Pinning the hash seed removes one source of run-to-run variation. It does not make an
   unreproducible run reproducible in general, and it does not remove the path mismatch problem
   for anything that runs these scripts by hand instead of through this wrapper.
"""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
# Destination inside the scratch tree -> what it should point at in this artifact.
INPUT_LINKS = {
    "data": ROOT / "data",
    "experiments/results": ROOT / "historical/experiments/results",
}


def mirror(source, destination):
    """Recreate `source` under `destination` as directories plus per-file symlinks."""
    destination.mkdir(parents=True, exist_ok=True)
    for entry in sorted(source.iterdir()):
        target = destination / entry.name
        if entry.is_dir():
            mirror(entry, target)
        elif not target.exists():
            target.symlink_to(entry.resolve())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("script", help="path to a runner under audit/scripts/")
    parser.add_argument("--keep", action="store_true", help="keep the scratch directory")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--hash-seed", default="0",
                        help="value for PYTHONHASHSEED in the child process, or 'random' to leave "
                             "it unset; see the note above on stratified_oof.py")
    parser.add_argument("passthrough", nargs=argparse.REMAINDER,
                        help="arguments forwarded to the script")
    args = parser.parse_args(argv)

    script = Path(args.script).resolve()
    if not script.is_file():
        raise SystemExit(f"no such runner: {script}")

    workdir = Path(tempfile.mkdtemp(prefix="webmix_imported_run_", dir=ROOT / "results"))
    try:
        for relative, source in INPUT_LINKS.items():
            if not source.is_dir():
                raise SystemExit(f"expected input tree is missing: {source}")
            mirror(source, workdir / relative)
        before = {path for path in workdir.rglob("*") if path.is_file()}

        environment = dict(os.environ)
        if args.hash_seed == "random":
            environment.pop("PYTHONHASHSEED", None)
        else:
            environment["PYTHONHASHSEED"] = args.hash_seed

        print(f"running {script.name} in {workdir} "
              f"(PYTHONHASHSEED={environment.get('PYTHONHASHSEED', 'unset')})", flush=True)
        completed = subprocess.run([args.python, str(script), *args.passthrough],
                                   cwd=workdir, env=environment)

        produced = sorted(path for path in workdir.rglob("*")
                          if path.is_file() and not path.is_symlink() and path not in before)
        if produced:
            destination = ROOT / "audit/results/imported_runs" / script.stem
            destination.mkdir(parents=True, exist_ok=True)
            for path in produced:
                shutil.copy2(path, destination / path.name)
                print(f"  wrote {destination.relative_to(ROOT) / path.name}")
        else:
            print("  the run produced no new files")
        return completed.returncode
    finally:
        if args.keep:
            print(f"scratch directory kept at {workdir}")
        else:
            shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
