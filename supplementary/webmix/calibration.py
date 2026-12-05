"""Independent training-component holdout calibration for actual controlled files."""

from pathlib import Path

import numpy as np

from .evaluation import _prediction_rows, prepare_external
from .features import LEXICAL_SPEC, lexical_matrix
from .folds import fixed_folds, require_binary
from .grouping import assert_disjoint
from .io import ValidationError, file_hash, portable_path, provenance, write_json, write_jsonl
from .models import XGB_PARAMS, score_report, validate_scores, xgb_classifier


def threshold_rates(y, scores, threshold):
    y, scores = validate_scores(y, scores, require_two_classes=False)
    if not np.isfinite(threshold):
        raise ValidationError("nonfinite threshold")
    positive = scores >= threshold
    human, synthetic = y == 0, y == 1
    return {"threshold": float(threshold), "predicted_positive_fraction": float(np.mean(positive)),
            "fpr": float(np.mean(positive[human])) if human.any() else None,
            "tpr": float(np.mean(positive[synthetic])) if synthetic.any() else None,
            "n_human": int(human.sum()), "n_synthetic": int(synthetic.sum())}


def calibrate_threshold(y, scores):
    """Maximize calibration-only Youden J; ties choose the higher threshold."""
    y, scores = validate_scores(y, scores)
    # Include the predict-none boundary even if a model emits probability 1.
    candidates = np.unique(np.r_[0.0, scores, np.nextafter(1.0, np.inf)])
    best = None
    for threshold in candidates:
        rates = threshold_rates(y, scores, threshold)
        key = (rates["tpr"] - rates["fpr"], float(threshold))
        if best is None or key > best[0]:
            best = key, rates
    if best[0][0] <= 0:
        raise ValidationError("calibration TPR <= FPR; prevalence correction is unidentifiable")
    return {**best[1], "youden_j": best[0][0], "criterion": "max calibration Youden J; ties higher threshold"}


def calibrate_controlled(train_path, universe_paths, test_paths, output_dir, *, text_variant="raw",
                         min_per_class=5):
    output_dir = Path(output_dir)
    # Preserve every controlled file's membership. No reconstruction from stale row split metadata.
    train, tests, grouping, exclusions = prepare_external(
        train_path, universe_paths, test_paths, text_variant=text_variant, dedup_test=False)
    train, X = lexical_matrix(train)
    require_binary([r.label for r in train], "calibration training pool", min_per_class)
    write_json(output_dir / "exclusions.json", exclusions)
    write_json(output_dir / "grouping.json", grouping.report)
    manifest_path = output_dir / "calibration_folds.json"
    assignment, _ = fixed_folds(train, grouping, manifest_path, min_per_class=min_per_class)
    calibration_mask = np.array([assignment[r.id] == 0 for r in train])
    fitting = [r for r in train if assignment[r.id] != 0]
    calibration = [r for r in train if assignment[r.id] == 0]
    assert_disjoint(fitting, calibration, grouping)
    y = np.array([r.label for r in train])
    model = xgb_classifier()
    model.fit(X[~calibration_mask], y[~calibration_mask])
    calibration_scores = model.predict_proba(X[calibration_mask])[:, 1]
    selected = calibrate_threshold(y[calibration_mask], calibration_scores)
    write_jsonl(output_dir / "calibration_predictions.jsonl",
                _prediction_rows(calibration, grouping, assignment, {"lexical_v2_xgb": calibration_scores}))
    model.save_model(output_dir / "calibrated_lexical_v2_model.json")
    memberships = {"fitting_ids": [r.id for r in fitting], "calibration_ids": [r.id for r in calibration],
                   "controlled_file_ids": {name: [r.id for r in rows] for name, rows in tests.items()}}
    write_json(output_dir / "partitions.json", memberships)
    results = {}
    for name, records in tests.items():
        records, features = lexical_matrix(records)
        assert_disjoint(fitting, records, grouping)
        assert_disjoint(calibration, records, grouping)
        scores = model.predict_proba(features)[:, 1]
        labels = [r.label for r in records]
        rates = threshold_rates(labels, scores, selected["threshold"])
        raw_estimate = (rates["predicted_positive_fraction"] - selected["fpr"]) / selected["youden_j"]
        results[name] = {"metrics": score_report(labels, scores, allow_single_class=True), "threshold_rates": rates,
                         "actual_fraction_from_file_labels": float(np.mean(labels)),
                         "corrected_fraction_unclipped": float(raw_estimate),
                         "corrected_fraction_clipped": float(np.clip(raw_estimate, 0, 1)),
                         "n_records": len(records), "source_files": [portable_path(p) for p in test_paths[name]]}
        write_jsonl(output_dir / f"{name}_predictions.jsonl",
                    ({**row, "predicted_label": int(row["scores"]["lexical_v2_xgb"] >= selected["threshold"])}
                     for row in _prediction_rows(records, grouping, None, {"lexical_v2_xgb": scores})))
    result = {"analysis": "actual_controlled_files_independent_group_holdout", "extractor": LEXICAL_SPEC,
              "text_variant": text_variant, "xgb_params": XGB_PARAMS,
              "calibration": selected, "calibration_metrics": score_report(y[calibration_mask], calibration_scores),
              "protocol": "Fold 0 is calibration ONLY; folds 1-4 fit XGB. No refit after calibration; no test tuning.",
              "controlled_results": results, "fold_manifest_sha256": file_hash(manifest_path),
              "limitations": ["Corrected fraction assumes calibration TPR/FPR transport to controlled distributions.",
                              "Point estimates only, not a finite-sample guarantee; no confidence intervals implemented.",
                              "Controlled files may overlap each other; they are not independent replications.",
                              "Single-class clean splits have undefined AUROC (null); FPR remains defined.",
                              "Known-lineage/exact-text exclusion does not guarantee absence of near duplicates."],
              "environment": provenance([train_path, *universe_paths, *(p for paths in test_paths.values() for p in paths)])}
    write_json(output_dir / "calibration.json", result)
    return result