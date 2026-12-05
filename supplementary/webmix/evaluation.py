"""Auditable CPU experiments: historical RAW CV and freshly extracted lexical OOD."""

from collections import Counter
from pathlib import Path

import numpy as np

from .features import (HISTORICAL_WARNING, LEXICAL_SPEC, historical_matrix, lexical_matrix)
from .folds import fixed_folds, require_binary, validate_assignment
from .grouping import assert_disjoint, build_components, split_overlap
from .io import (ValidationError, file_hash, merge_records, provenance, read_records,
                 text_hash, write_json, write_jsonl)
from .models import (XGB_PARAMS, auroc, length_pipeline, log_lengths, residual_pipeline,
                     score_report, xgb_classifier)
from .text import transform_records


def load_universe(train_path, universe_paths):
    train = read_records(train_path)
    universe = merge_records(train, *(read_records(p) for p in universe_paths))
    return train, universe


def _prediction_rows(records, grouping, assignment, scores):
    for index, record in enumerate(records):
        yield {"id": record.id, "fold": assignment[record.id] if assignment else None,
               "label": record.label, "length": len(record.text.split()),
               "component": grouping.groups[record.id], "text_sha256": text_hash(record.text),
               "scores": {name: float(values[index]) for name, values in scores.items()}}


def cross_validate(records, X, grouping, assignment, *, min_per_class=5, feature_name="lexical_v2_xgb"):
    """All estimators/transforms instantiated inside the fold. Same sorted ID order."""
    if [r.id for r in records] != sorted(r.id for r in records):
        raise ValidationError("CV records must be sorted by ID to match the feature matrix")
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or len(X) != len(records) or not np.isfinite(X).all():
        raise ValidationError("invalid/alignment-mismatched feature matrix")
    checks = validate_assignment(records, grouping, assignment, min_per_class=min_per_class)
    y = np.array([r.label for r in records])
    lengths = log_lengths([len(r.text.split()) for r in records])
    augmented = np.column_stack([lengths, X])
    names = (feature_name, "length_only_logistic", "length_residualized_xgb")
    scores = {name: np.full(len(records), np.nan) for name in names}
    folds = []
    for fold in range(5):
        test = np.array([assignment[r.id] == fold for r in records])
        train = ~test
        estimators = {names[0]: (xgb_classifier(), X), names[1]: (length_pipeline(), lengths),
                      names[2]: (residual_pipeline(), augmented)}
        fold_result = {"fold": fold, "checks": checks[fold], "metrics": {}, "train_only_transforms": {}}
        for name, (model, data) in estimators.items():
            model.fit(data[train], y[train])
            prediction = model.predict_proba(data[test])[:, 1]
            scores[name][test] = prediction
            fold_result["metrics"][name] = score_report(y[test], prediction)
            if name == names[1]:
                scale = model.named_steps["scale"]
                fold_result["train_only_transforms"][name] = {"mean": scale.mean_.tolist(), "scale": scale.scale_.tolist()}
            elif name == names[2]:
                regression = model.named_steps["residualize"].regression_
                fold_result["train_only_transforms"][name] = {"coef": regression.coef_.tolist(),
                                                              "intercept": regression.intercept_.tolist()}
        folds.append(fold_result)
    return {"folds": folds, "pooled": {name: score_report(y, value) for name, value in scores.items()},
            "mean_fold_auroc": {name: float(np.mean([f["metrics"][name]["auroc"] for f in folds])) for name in names},
            "length_definition": "log of whitespace word count, recalculated from the evaluated text",
            "xgb_params": XGB_PARAMS}, scores


def evaluate_cached(train_path, universe_paths, cache_dir, output_dir, *, min_per_class=5):
    output_dir = Path(output_dir)
    train, universe = load_universe(train_path, universe_paths)
    grouping = build_components(universe)
    records, X, coverage, cache_paths = historical_matrix(train, cache_dir)
    write_json(output_dir / "feature_coverage.json", coverage)
    write_json(output_dir / "grouping.json", grouping.report)
    manifest = output_dir / "folds.json"
    assignment, _ = fixed_folds(records, grouping, manifest, min_per_class=min_per_class)
    report, scores = cross_validate(records, X, grouping, assignment, min_per_class=min_per_class,
                                    feature_name="historical_full19_xgb")
    write_jsonl(output_dir / "oof_predictions.jsonl", _prediction_rows(records, grouping, assignment, scores))
    band = np.array([219 <= len(r.text.split()) <= 240 for r in records])
    band_records = [r for r, included in zip(records, band) if included]
    band_assignment = {r.id: assignment[r.id] for r in band_records}
    sensitivity = {"name": "219-240 shared-length-band sensitivity; NOT matching",
                   "bounds_inclusive": [219, 240], "n": len(band_records),
                   "class_counts": dict(Counter(str(r.label) for r in band_records)),
                   "protocol": "Restrict BOTH training and held-out rows to the band; refit using SAME base fold IDs, no resplitting.",
                   "min_per_class_per_partition": min_per_class}
    # Preflight every restricted fold before fitting any band estimator.
    try:
        validate_assignment(band_records, grouping, band_assignment, min_per_class=min_per_class)
    except ValidationError as exc:
        sensitivity.update({"status": "skipped_invalid_or_tiny_fixed_fold", "reason": str(exc)})
    else:
        band_report, band_scores = cross_validate(band_records, X[band], grouping, band_assignment,
                              min_per_class=min_per_class, feature_name="historical_full19_xgb")
        sensitivity.update({"status": "evaluated", "results": band_report})
        write_jsonl(output_dir / "band_oof_predictions.jsonl",
                    _prediction_rows(band_records, grouping, band_assignment, band_scores))
    result = {"analysis": "historical_RAW_full19", "warning": HISTORICAL_WARNING,
              "results": report, "shared_band_sensitivity": sensitivity,
              "fold_manifest_sha256": file_hash(manifest), "feature_coverage": coverage,
              "artifacts_sha256": {"oof_predictions.jsonl": file_hash(output_dir / "oof_predictions.jsonl")},
              "environment": provenance([train_path, *universe_paths, *cache_paths])}
    write_json(output_dir / "evaluation.json", result)
    return result


def deduplicate(records):
    seen, kept, dropped = {}, [], []
    for record in sorted(records, key=lambda r: r.id):
        key = text_hash(record.text)
        if key in seen:
            if record.label != seen[key].label:
                raise ValidationError("inconsistent duplicate text labels")
            dropped.append({"id": record.id, "representative": seen[key].id})
        else:
            seen[key] = record
            kept.append(record)
    return kept, dropped


def prepare_external(train_path, universe_paths, test_paths, *, text_variant="raw", dedup_test=True):
    train, raw_universe = load_universe(train_path, universe_paths)
    # Each test path is a distinct evaluation (combine complementary single-class files explicitly via CLI).
    tests = {name: merge_records(*(read_records(p) for p in paths)) for name, paths in test_paths.items()}
    raw_universe = merge_records(raw_universe, *tests.values())
    build_components(raw_universe)  # Do not let stripping hide conflicting raw identities/labels.
    universe = transform_records(raw_universe, text_variant)
    grouping = build_components(universe, additional_texts=raw_universe)
    train, train_duplicates = deduplicate(transform_records(train, text_variant))
    duplicates = {}
    for name in tests:
        tests[name] = transform_records(tests[name], text_variant)
        if dedup_test:
            tests[name], duplicates[name] = deduplicate(tests[name])
        else:
            tests[name] = sorted(tests[name], key=lambda r: r.id)
            duplicates[name] = []
    all_test = [r for records in tests.values() for r in records]
    before = split_overlap(train, all_test, grouping)
    test_components = {grouping.groups[r.id] for r in all_test}
    excluded = [r.id for r in train if grouping.groups[r.id] in test_components]
    train = [r for r in train if grouping.groups[r.id] not in test_components]
    after = assert_disjoint(train, all_test, grouping)
    if not train:
        raise ValidationError("no training rows after test-component exclusion")
    return train, tests, grouping, {"train_duplicate_removals": train_duplicates,
                                   "test_duplicate_removals": duplicates,
                                   "train_ids_excluded_by_test_component": excluded,
                                   "overlap_before_exclusion": before, "overlap_after_exclusion": after,
                                   "policy": "Preserve test lineage; remove ALL overlapping training components before fitting.",
                                   "text_variant": text_variant,
                                   "near_duplicate_guarantee": False}


def evaluate_lexical(train_path, universe_paths, test_paths, output_dir, *, text_variant="raw",
                     min_per_class=5):
    output_dir = Path(output_dir)
    train, tests, grouping, exclusions = prepare_external(train_path, universe_paths, test_paths,
                                                         text_variant=text_variant)
    train, X = lexical_matrix(train)
    require_binary([r.label for r in train], "lexical train", min_per_class)
    # Single-class files must be combined with their human/synthetic counterpart; no fabricated AUROC.
    for name, records in tests.items():
        require_binary([r.label for r in records], f"lexical test {name}", min_per_class)
    write_json(output_dir / "exclusions.json", exclusions)
    write_json(output_dir / "grouping.json", grouping.report)
    manifest = output_dir / "folds.json"
    assignment, _ = fixed_folds(train, grouping, manifest, min_per_class=min_per_class)
    cv_report, cv_scores = cross_validate(train, X, grouping, assignment, min_per_class=min_per_class)
    write_jsonl(output_dir / "train_oof_predictions.jsonl", _prediction_rows(train, grouping, assignment, cv_scores))
    lengths = log_lengths([len(r.text.split()) for r in train])
    models = {"lexical_v2_xgb": (xgb_classifier(), X),
              "length_only_logistic": (length_pipeline(), lengths),
              "length_residualized_xgb": (residual_pipeline(), np.column_stack([lengths, X]))}
    for model, data in models.values():
        model.fit(data, np.array([r.label for r in train]))
    models["lexical_v2_xgb"][0].save_model(output_dir / "lexical_v2_model.json")
    residual = models["length_residualized_xgb"][0]
    residual.named_steps["xgb"].save_model(output_dir / "residual_xgb_model.json")
    length = models["length_only_logistic"][0]
    write_json(output_dir / "model_schema.json", {
        "extractor": LEXICAL_SPEC, "text_variant": text_variant, "positive_class": "synthetic",
        "length_scaler_mean": length.named_steps["scale"].mean_.tolist(),
        "length_scaler_scale": length.named_steps["scale"].scale_.tolist(),
        "length_logistic_coef": length.named_steps["logistic"].coef_.tolist(),
        "length_logistic_intercept": length.named_steps["logistic"].intercept_.tolist(),
        "residual_coef": residual.named_steps["residualize"].regression_.coef_.tolist(),
        "residual_intercept": residual.named_steps["residualize"].regression_.intercept_.tolist()})
    test_results, coverage = {}, {"train": {"n": len(train), "ids": [r.id for r in train], "coverage": 1.0}}
    for name, records in tests.items():
        records, features = lexical_matrix(records)
        test_lengths = log_lengths([len(r.text.split()) for r in records])
        data = {"lexical_v2_xgb": features, "length_only_logistic": test_lengths,
            "length_residualized_xgb": np.column_stack([test_lengths, features])}
        predictions = {key: model.predict_proba(data[key])[:, 1] for key, (model, _) in models.items()}
        test_results[name] = {"metrics": reports(records, predictions),
                      "strata": stratified_reports(records, predictions),
                      "lengths": length_summary(records),
                      "overlap": assert_disjoint(train, records, grouping)}
        coverage[name] = {"n": len(records), "ids": [r.id for r in records], "coverage": 1.0}
        write_jsonl(output_dir / f"{name}_predictions.jsonl",
                    _prediction_rows(records, grouping, None, predictions))
    write_json(output_dir / "feature_coverage.json", {"extractor": LEXICAL_SPEC, "datasets": coverage,
                                                     "missing_value_policy": "fail; never impute"})
    result = {"analysis": "fresh_shared_lexical_v2", "extractor": LEXICAL_SPEC, "text_variant": text_variant,
              "training_cv": cv_report, "training_lengths": length_summary(train),
              "test_results": test_results, "xgb_params": XGB_PARAMS,
              "fold_manifest_sha256": file_hash(manifest), "historical_models_reused": False,
              "limitations": ["Exact duplicate/known-lineage exclusion only; no near-duplicate guarantee.",
                              "Test sets may overlap each other; their metrics are not independent replications.",
                              "No hyperparameter selection or threshold tuning uses external test labels."],
              "environment": provenance([train_path, *universe_paths, *(p for paths in test_paths.values() for p in paths)])}
    write_json(output_dir / "evaluation.json", result)
    return result


def reports(records, scores):
    return {name: score_report([r.label for r in records], prediction, allow_single_class=True)
            for name, prediction in scores.items()}


def length_summary(records):
    return {str(label): {"n": len(values), "mean": float(np.mean(values)),
                         "quantiles_0_25_50_75_100": np.quantile(values, [0, .25, .5, .75, 1]).tolist()}
            for label in (0, 1) if (values := [len(r.text.split()) for r in records if r.label == label])}


def stratified_reports(records, scores):
    """Descriptive fixed predictions, never refit/select using subgroup labels."""
    result = {}
    for field in ("domain", "generation", "model"):
        value = lambda r: str(r.metadata.get(field, r.metadata.get("source_model", "<missing>"))
                              if field == "model" else r.metadata.get(field, "<missing>"))
        entries = {}
        for key in sorted({value(r) for r in records if field == "domain" or r.label == 1}):
            mask = np.array([value(r) == key or (field != "domain" and r.label == 0) for r in records])
            selected = [r for r, include in zip(records, mask) if include]
            entries[key] = reports(selected, {name: values[mask] for name, values in scores.items()})
        result[field] = entries
    return {"policy": "Domain subsets; each synthetic generation/model compared with ALL evaluated humans. "
                      "Overlapping descriptive strata, not independent or cross-depth transfer experiments.",
            "by_field": result}


def evaluate_master(master_path, universe_paths, output_dir, *, text_variant="raw", min_per_class=5):
    """Fresh features for every master depth; ID joins only, no historical cache inputs."""
    output_dir = Path(output_dir)
    raw, universe = load_universe(master_path, universe_paths)
    build_components(universe)
    transformed = transform_records(universe, text_variant)
    grouping = build_components(transformed, additional_texts=universe)
    records, duplicates = deduplicate(transform_records(raw, text_variant))
    records, X = lexical_matrix(records)
    assignment, _ = fixed_folds(records, grouping, output_dir / "folds.json", min_per_class=min_per_class)
    report, scores = cross_validate(records, X, grouping, assignment, min_per_class=min_per_class)
    write_jsonl(output_dir / "oof_predictions.jsonl", _prediction_rows(records, grouping, assignment, scores))
    write_json(output_dir / "exclusions.json", {"duplicate_removals": duplicates})
    write_json(output_dir / "grouping.json", grouping.report)
    band = np.array([219 <= len(r.text.split()) <= 240 for r in records])
    band_records = [r for r, keep in zip(records, band) if keep]
    band_assignment = {r.id: assignment[r.id] for r in band_records}
    sensitivity = {"bounds": [219, 240], "n": len(band_records),
                   "protocol": "Restrict train AND test to shared band, keep original fold IDs, refit; NOT matching."}
    try:
        validate_assignment(band_records, grouping, band_assignment, min_per_class=min_per_class)
    except ValidationError as exc:
        sensitivity.update(status="skipped_invalid_or_tiny_fixed_fold", reason=str(exc))
    else:
        band_report, band_scores = cross_validate(band_records, X[band], grouping, band_assignment,
                                                  min_per_class=min_per_class)
        sensitivity.update(status="evaluated", results=band_report)
        write_jsonl(output_dir / "band_oof_predictions.jsonl",
                    _prediction_rows(band_records, grouping, band_assignment, band_scores))
    result = {"analysis": "fresh_lexical_master_grouped_cv", "extractor": LEXICAL_SPEC,
              "text_variant": text_variant, "input_n": len(raw), "evaluated_n": len(records),
              "results": report, "strata": stratified_reports(records, scores),
              "lengths": length_summary(records), "shared_band_sensitivity": sensitivity,
              "fold_manifest_sha256": file_hash(output_dir / "folds.json"),
              "historical_models_reused": False,
              "limitations": ["New four-feature CPU baseline, NOT full SynDet or a historical reproduction.",
                              "All depths enter grouped CV; per-depth OOF strata are NOT cross-depth transfer.",
                              "Residualization removes a fitted linear log-length trend, not all length information.",
                              "Exact/known-lineage grouping does not detect near duplicates.",
                              "Raw/stripped group membership can differ; compare their saved IDs before paired claims."],
              "environment": provenance([master_path, *universe_paths])}
    write_json(output_dir / "evaluation.json", result)
    return result