"""python -m webmix: local-only auditing and CPU evaluation."""

import argparse
import json
from pathlib import Path
import re
import sys

from .io import ValidationError

DEFAULT_ROOT = Path(__file__).resolve().parents[1]
TRAIN = "data/benchmark/webmix_collapse_v5_train.jsonl"
MASTER = "data/benchmark/webmix_collapse_v5_master.jsonl"
SEED = "data/seed/seed_corpus.jsonl"
LINEAGE = "data/lineage/ood_lineage.jsonl"
CACHE = "historical/experiments/results"


def _path(root, value):
    value = Path(value)
    return (root / value).resolve() if not value.is_absolute() else value.resolve()


def _output(root, value, subtree="results"):
    path = _path(root, value)
    allowed = (root / subtree).resolve()
    if not allowed.is_relative_to(root) or not path.is_relative_to(allowed):
        raise ValidationError(f"outputs must stay within {root / subtree}; input trees are read-only")
    return path


def _test_paths(root, specifications, *, controlled=False):
    result = {}
    if not specifications and controlled:
        paths = sorted((root / "data/controlled_splits").glob("webmix_collapse_*.jsonl"))
        specifications = [f"{path.stem}={path}" for path in paths]
    for specification in specifications or []:
        if "=" not in specification:
            raise ValidationError("--test expects NAME=PATH; repeat NAME to combine complementary files")
        name, path = specification.split("=", 1)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
            raise ValidationError("test NAME must use only letters, digits, underscores and hyphens")
        if name in ("train", "train_oof", "calibration"):
            raise ValidationError(f"reserved test name: {name}")
        result.setdefault(name, []).append(_path(root, path))
    if not result:
        raise ValidationError("no test files; supply --test NAME=PATH")
    return result


def parser():
    p = argparse.ArgumentParser(prog="python -m webmix", description="Deterministic local CPU audit/evaluation. No downloads or original script imports.")
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="package root; all output confined to results/ and derived/")
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("audit", help="audit all data JSONL; write results/audit.json and separate derived R1 text")
    a.add_argument("--data-dir", default="data")
    a.add_argument("--fail-on-issues", action="store_true", help="write the complete report then exit 2 if validation issues exist")
    for command, help_text in (
            ("evaluate-master", "fresh grouped lexical/length CV across ALL master depths; no historical cache"),
            ("folds", "create/verify fixed 5-fold component ID manifests"),
            ("evaluate-cached", "historical RAW full19 CV ONLY; not repaired extraction or train/OOD comparison"),
            ("evaluate-lexical", "fresh shared lexical_v2: grouped training CV and held-out test evaluation"),
            ("calibrate", "training-group holdout threshold calibration on ACTUAL controlled split files")):
        a = sub.add_parser(command, help=help_text)
        a.add_argument("--train", default=TRAIN)
        a.add_argument("--master", default=MASTER)
        a.add_argument("--seed-corpus", default=SEED)
        a.add_argument("--universe", action="append", default=[], help="additional lineage universe file; repeatable")
        a.add_argument("--output-dir", default=f"results/{command}")
        a.add_argument("--min-per-class", type=int, default=5, help="minimum class rows per CV partition; must be >=2")
        if command in ("evaluate-cached", "folds"):
            a.add_argument("--cache-dir", default=CACHE)
        if command == "folds":
            a.add_argument("--cached-intersection", action="store_true")
            a.add_argument("--verify", action="store_true", help="require an existing manifest; never create one")
        if command in ("evaluate-lexical", "calibrate"):
            a.add_argument("--test", action="append", default=[], help="NAME=PATH; repeat NAME to combine files (e.g. original human+synthetic)")
        if command in ("evaluate-master", "evaluate-lexical", "calibrate"):
            a.add_argument("--text-variant", choices=("raw", "r1-stripped"), default="raw",
                           help="identical preprocessing for train/test/universe; malformed tags preserved")
    return p


def run(args):
    root = args.root.resolve()
    if args.command == "audit":
        from .audit import audit
        output = _output(root, "results/audit.json")
        derived = _output(root, "derived/r1", "derived")
        data = _path(root, args.data_dir)
        if derived.is_relative_to(data) or output.is_relative_to(data):
            raise ValidationError("audit output cannot be inside its input data tree")
        result = audit(data, output, derived)
        print(json.dumps({"audit": str(output), "validation_issues": result["validation_issue_count"]}))
        return 2 if args.fail_on_issues and result["validation_issue_count"] else 0
    if args.min_per_class < 2:
        raise ValidationError("--min-per-class must be >= 2; tiny/single-class folds are invalid")
    train = _path(root, args.train)
    universe = [_path(root, p) for p in [args.master, args.seed_corpus, LINEAGE, *args.universe]]
    output = _output(root, args.output_dir)
    inputs = [train, *universe]
    if args.command in ("evaluate-lexical", "calibrate"):
        tests = _test_paths(root, args.test, controlled=args.command == "calibrate")
        inputs.extend(p for paths in tests.values() for p in paths)
    if any(p.is_relative_to(output) for p in inputs):
        raise ValidationError("input files cannot reside in the output directory")
    if args.command == "evaluate-master":
        from .evaluation import evaluate_master
        evaluate_master(_path(root, args.master), universe, output, text_variant=args.text_variant,
                        min_per_class=args.min_per_class)
    elif args.command == "evaluate-cached":
        from .evaluation import evaluate_cached
        cache = _path(root, args.cache_dir)
        if cache.is_relative_to(output) or output.is_relative_to(cache):
            raise ValidationError("cache input and output directories must be separate")
        evaluate_cached(train, universe, cache, output, min_per_class=args.min_per_class)
    elif args.command == "folds":
        from .evaluation import load_universe
        from .features import historical_matrix
        from .folds import fixed_folds
        from .grouping import build_components
        from .io import write_json
        records, all_records = load_universe(train, universe)
        grouping = build_components(all_records)
        if args.cached_intersection:
            records, _, coverage, _ = historical_matrix(records, _path(root, args.cache_dir))
            write_json(output / "feature_coverage.json", coverage)
        manifest = output / "folds.json"
        if args.verify and not manifest.is_file():
            raise ValidationError(f"manifest does not exist: {manifest}")
        fixed_folds(records, grouping, manifest, min_per_class=args.min_per_class)
        write_json(output / "grouping.json", grouping.report)
    elif args.command == "evaluate-lexical":
        from .evaluation import evaluate_lexical
        evaluate_lexical(train, universe, tests, output, text_variant=args.text_variant,
                         min_per_class=args.min_per_class)
    elif args.command == "calibrate":
        from .calibration import calibrate_controlled
        calibrate_controlled(train, universe, tests, output, text_variant=args.text_variant,
                             min_per_class=args.min_per_class)
    print(json.dumps({"command": args.command, "output": str(output), "status": "complete"}))
    return 0


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return run(args)
    except (ValidationError, OSError, json.JSONDecodeError) as exc:
        print(f"webmix: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())