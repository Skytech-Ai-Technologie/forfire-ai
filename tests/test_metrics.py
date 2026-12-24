"""Tests for IoU matching, classification and structured-output metrics."""
import pytest

from forfire.evaluation.classification_metrics import (
    binary_metrics,
    bootstrap_scene_ci,
    classification_metrics,
    flag_counts,
    per_class_metrics,
)
from forfire.evaluation.detection_metrics import (
    aggregate_localization,
    boxes_in_range,
    iou_xywh,
    localization_metrics,
    match_detections,
)
from forfire.evaluation.json_metrics import json_metrics


def obj(name, box):
    return {"class": name, "bbox_xywh_normalized": box}


# ---------------------------------------------------------------- IoU / matching
def test_iou_identical_and_disjoint():
    assert iou_xywh([0.5, 0.5, 0.2, 0.2], [0.5, 0.5, 0.2, 0.2]) == pytest.approx(1.0)
    assert iou_xywh([0.1, 0.1, 0.1, 0.1], [0.9, 0.9, 0.1, 0.1]) == 0.0


def test_iou_hand_computed():
    # a: [0,0]-[0.4,0.4] area .16 ; b: [0.2,0.2]-[0.6,0.6] area .16 ; inter .04 ; union .28
    assert iou_xywh([0.2, 0.2, 0.4, 0.4], [0.4, 0.4, 0.4, 0.4]) == pytest.approx(0.04 / 0.28)


def test_matching_is_one_to_one_and_class_aware():
    truth = [obj("fire", [0.5, 0.5, 0.2, 0.2])]
    predicted = [obj("fire", [0.5, 0.5, 0.2, 0.2]), obj("fire", [0.51, 0.5, 0.2, 0.2]),
                 obj("smoke", [0.5, 0.5, 0.2, 0.2])]
    m = match_detections(truth, predicted, 0.5)
    assert (m["tp"], m["fp"], m["fn"]) == (1, 2, 0)


def test_best_iou_wins():
    truth = [obj("fire", [0.5, 0.5, 0.2, 0.2])]
    predicted = [obj("fire", [0.55, 0.5, 0.2, 0.2]), obj("fire", [0.5, 0.5, 0.2, 0.2])]
    assert match_detections(truth, predicted, 0.5)["matched_ious"] == [pytest.approx(1.0)]


def test_thresholds_change_counts():
    truth = [obj("fire", [0.5, 0.5, 0.2, 0.2])]
    predicted = [obj("fire", [0.58, 0.5, 0.2, 0.2])]       # inter 0.12x0.2, IoU = 0.024/0.056 = 0.43
    assert match_detections(truth, predicted, 0.3)["tp"] == 1
    assert match_detections(truth, predicted, 0.5)["tp"] == 0
    assert match_detections(truth, predicted, 0.5)["fp"] == 1


def test_invalid_boxes_never_match():
    truth = [obj("fire", [0.5, 0.5, 0.2, 0.2])]
    for bad in ([0.5, 0.5, 0.0, 0.2], [0.5, 0.5], "nope", None):
        assert match_detections(truth, [obj("fire", bad)], 0.5)["tp"] == 0


def test_aggregate_localization_pools_counts():
    a = localization_metrics([obj("fire", [0.5, 0.5, 0.2, 0.2])], [obj("fire", [0.5, 0.5, 0.2, 0.2])])
    b = localization_metrics([obj("smoke", [0.5, 0.5, 0.2, 0.2])], [obj("fire", [0.5, 0.5, 0.2, 0.2])])
    summary = aggregate_localization([a, b])
    assert {k: summary["0.5"]["all"][k] for k in ("tp", "fp", "fn")} == {"tp": 1, "fp": 1, "fn": 1}
    assert summary["0.5"]["fire"]["precision"] == pytest.approx(0.5)
    assert summary["0.5"]["smoke"]["recall"] == 0.0


def test_boxes_in_range():
    answer = {"objects": [obj("fire", [0.5, 0.5, 0.2, 0.2]), obj("fire", [1.4, 0.5, 0.2, 0.2]),
                         obj("fire", [0.5, 0.5, 0.0, 0.2])]}
    assert boxes_in_range(answer) == (1, 2)


# ---------------------------------------------------------------- classification
def test_perfect_classification():
    y = ["fire_only", "neither", "smoke_only", "fire_and_smoke"]
    m = classification_metrics(y, y)
    assert m["accuracy"] == 1.0 and m["macro_f1"] == 1.0 and m["invalid_predictions"] == 0


def test_hand_computed_metrics():
    truth = ["fire_only", "fire_only", "fire_only", "neither", "neither", "smoke_only"]
    pred = ["fire_only", "smoke_only", "invalid", "neither", "fire_only", "smoke_only"]
    m = classification_metrics(truth, pred)
    assert m["accuracy"] == pytest.approx(3 / 6)
    # fire_only: tp1 fp1 fn2 ; smoke_only: tp1 fp1 fn0 ; fire_and_smoke: support 0
    assert m["per_class"]["fire_only"]["recall"] == pytest.approx(1 / 3)
    assert m["per_class"]["smoke_only"]["precision"] == pytest.approx(0.5)
    assert m["per_class"]["neither"]["recall"] == pytest.approx(0.5)
    assert m["invalid_predictions"] == 1
    # fire_only F1 0.4 (P .5, R 1/3); smoke_only 2/3 (P .5, R 1); neither 2/3 (P 1, R .5)
    expected = (0.4 + 2 / 3 + 2 / 3 + 0.0) / 4
    assert m["macro_f1"] == pytest.approx(expected)
    assert m["confusion_matrix_rows_truth_cols_pred"][0] == [1, 1, 0, 0, 1]


def test_flag_counts_treat_unparseable_as_errors():
    truth = [True, True, False, False]
    pred = [True, None, True, False]
    m = flag_counts(truth, pred)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1, 1, 1, 1)
    assert m["false_positive_rate"] == pytest.approx(0.5)


def test_binary_metrics_hand_computed():
    m = binary_metrics(tp=8, fp=2, tn=90, fn=2)
    assert m["precision"] == pytest.approx(0.8)
    assert m["recall"] == pytest.approx(0.8)
    assert m["specificity"] == pytest.approx(90 / 92)
    assert m["f1"] == pytest.approx(0.8)


def test_bootstrap_ci_brackets_a_perfect_score():
    y = ["fire_only", "neither"] * 20
    ci = bootstrap_scene_ci(y, y, resamples=100)
    assert ci["accuracy"]["low"] == ci["accuracy"]["high"] == 1.0


def test_per_class_metrics_hand_computed():
    matrix = [[4, 1], [2, 3]]
    m = per_class_metrics(matrix, ["a", "b"])
    assert m["a"]["precision"] == pytest.approx(4 / 6) and m["a"]["recall"] == pytest.approx(0.8)
    assert m["b"]["support"] == 5


# ---------------------------------------------------------------- JSON quality
GOOD = '{"fire_detected": true, "smoke_detected": false, "objects": [{"class": "fire", "bbox_xywh_normalized": [0.5, 0.5, 0.2, 0.2]}], "scene_label": "fire_only"}'


def test_json_metrics_counts():
    truth = [{"objects": []}, {"objects": [{"class": "fire"}]}]
    texts = [GOOD, "```json\n" + GOOD + "\n```"]
    m = json_metrics(truth, texts)
    assert m["json_parse_rate"] == 1.0 and m["schema_valid_rate"] == 1.0
    assert m["images_with_hallucinated_class"] == 1     # first image has no objects in truth


def test_json_metrics_failures_are_counted_not_repaired():
    texts = ["no json here", '{"fire_detected": true}', GOOD]
    m = json_metrics([{"objects": [{"class": "fire"}]}] * 3, texts)
    assert m["json_parse_rate"] == pytest.approx(2 / 3)
    assert m["schema_valid_rate"] == pytest.approx(1 / 3)
    assert m["unparseable_outputs"] == 1 and m["invalid_schema_outputs"] == 1
    assert m["missing_fields"]
