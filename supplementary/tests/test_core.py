import json

import numpy as np
import pytest

from webmix.calibration import calibrate_threshold, threshold_rates
from webmix.features import lexical_matrix, lexical_v2
from webmix.folds import fixed_folds, validate_assignment
from webmix.grouping import assert_disjoint, build_components, inferred_seed_id
from webmix.io import Record, ValidationError, merge_records, parse_label, read_records, text_hash
from webmix.models import LengthResidualizer, log_lengths, score_report
from webmix.text import strip_think, transform_records


def row(identifier, text, label=0, **metadata):
    return Record.from_dict(dict(id=identifier, text=text, is_synthetic=label, **metadata))


@pytest.mark.parametrize("value,expected", [(True, 1), (False, 0), ("True", 1), ("False", 0), ("0", 0), ("1", 1), (0, 0), (1, 1)])
def test_labels(value, expected):
    assert parse_label(value) == expected


@pytest.mark.parametrize("value", [None, 1.0, 0.0, 2, "false", "yes", [], {}])
def test_bad_labels(value):
    with pytest.raises(ValidationError):
        parse_label(value)


def test_lexical_formula_and_order():
    features = lexical_v2("A a b c")
    assert features["lex_ttr"] == .75
    assert features["lex_hapax_ratio"] == .5
    assert features["lex_yules_k"] == 1250
    assert features["lex_bigram_entropy"] == pytest.approx(np.log2(3))
    records, matrix = lexical_matrix([row("z", "x"), row("a", "A a b c")])
    assert [r.id for r in records] == ["a", "z"]
    assert matrix[1].tolist() == [1, 1, 0, 0]
    assert text_hash("Ａ  B\n") == text_hash("a b")


@pytest.mark.parametrize("text,status,expected", [
    ("before <think>reason</think> answer", "stripped", "before   answer"),
    ("<THINK>a</THINK>ok", "stripped", "ok"),
    ("<think>reason", "malformed_preserved", "<think>reason"),
    ("<think>x<think>y</think></think>a", "malformed_preserved", "<think>x<think>y</think></think>a"),
    ("<think>x</think>", "empty_answer_preserved", "<think>x</think>"),
    ("plain answer", "no_tags", "plain answer"),
])
def test_stripping(text, status, expected):
    derived, actual_status = strip_think(text)
    assert derived == expected
    assert actual_status == status


def test_strip_recomputes_every_lexical_feature():
    raw = row("r", "<think>a a a b b c</think>answer answer", 1)
    transformed = transform_records([raw], "r1-stripped")[0]
    assert transformed.text == "answer answer"
    _, matrix = lexical_matrix([transformed])
    assert matrix[0].tolist() == [.5, 0, 5000, 0]
    assert raw.text.startswith("<think>")
    assert len(transformed.text.split()) == 2


def test_duplicate_and_missing_parent_transitive_grouping():
    records = [row("first", "SAME TEXT"), row("second", "same  text"),
               row("child", "other words", 1, parent_id="first"),
               row("sibling1", "one", 1, parent_id="absent"),
               row("sibling2", "two", 1, parent_id="absent")]
    grouping = build_components(records)
    assert grouping.groups["first"] == grouping.groups["child"] == grouping.groups["second"]
    assert grouping.groups["sibling1"] == grouping.groups["sibling2"]
    with pytest.raises(ValidationError):
        assert_disjoint(records[:1], records[2:3], grouping)


def test_lineage_conventions_and_prompt_siblings():
    assert inferred_seed_id("amazon_00173_synth_gemma2_2b") == "amazon_00173"
    assert inferred_seed_id("imdb_00000_gpt-4o") is None
    assert inferred_seed_id("imdb_00000_gpt-4o-mini") is None
    records = [row("a", "first answer", 1, generation_type="original", prompt="write a blog"),
               row("b", "second answer", 1, generation_type="original", prompt="write a blog")]
    grouping = build_components(records)
    assert grouping.groups["a"] == grouping.groups["b"]


def test_conflicts_fail_closed():
    with pytest.raises(ValidationError):
        build_components([row("a", "same", 0), row("b", "same", 1)])
    with pytest.raises(ValidationError):
        merge_records([row("a", "one")], [row("a", "two")])


def test_residualizer_uses_only_fit_rows():
    train = np.array([[1., 3., 8.], [2., 5., 11.], [3., 7., 14.]])
    model = LengthResidualizer().fit(train)
    coef = model.regression_.coef_.copy()
    heldout = np.array([[100., 500., 900.]])
    assert model.transform(heldout)[0].tolist() == pytest.approx([299., 595.])
    np.testing.assert_array_equal(model.regression_.coef_, coef)
    np.testing.assert_allclose(model.transform(train), 0, atol=1e-10)


def test_calibration_and_single_class_metrics():
    selected = calibrate_threshold([0, 0, 1, 1], [.1, .2, .8, .9])
    assert selected["threshold"] == .8
    assert selected["youden_j"] == 1
    assert threshold_rates([0, 0], [.1, .9], .8)["fpr"] == .5
    assert score_report([0, 0], [.1, .9], allow_single_class=True)["auroc"] is None
    with pytest.raises(ValidationError):
        calibrate_threshold([0, 1], [.5, .5])
    with pytest.raises(ValidationError):
        score_report([0, 1], [.1, np.nan])
    with pytest.raises(ValidationError):
        log_lengths([0, 1])


def test_manifest_reuse_and_tampering(tmp_path):
    records = [row(f"{label}_{i:03d}", f"label {label} item {i}", label)
               for label in (0, 1) for i in range(50)]
    grouping = build_components(records)
    path = tmp_path / "folds.json"
    assignment, _ = fixed_folds(records, grouping, path, min_per_class=2)
    again, _ = fixed_folds(list(reversed(records)), grouping, path, min_per_class=2)
    assert assignment == again
    validate_assignment(records, grouping, assignment, min_per_class=2)
    manifest = json.loads(path.read_text())
    manifest["rows"][0]["fold"] = (manifest["rows"][0]["fold"] + 1) % 5
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValidationError, match="hash mismatch"):
        fixed_folds(records, grouping, path, min_per_class=2)


def test_reader_reports_invalid_rows_without_fabrication(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"text":"no id","is_synthetic":true}\n')
    records, errors = read_records(path, collect_errors=True)
    assert not records and len(errors) == 1
    with pytest.raises(ValidationError):
        read_records(path)