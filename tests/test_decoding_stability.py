"""Tests for the decoding-stability summary logic."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

from check_decoding_stability import bootstrap_rate, box_agreement, same_label_flags, summarize  # noqa: E402


def row(label="fire_only", objects=None, text=None):
    answer = {"scene_label": label, "fire_detected": "fire" in label, "smoke_detected": "smoke" in label,
              "objects": objects or []}
    return {"schema_valid": True, "answer": answer, "output_text": text or str(answer)}


def test_identical_rows_agree_on_everything():
    rows = [row("fire_only", [{"class": "fire", "bbox_xywh_normalized": [0.5, 0.5, 0.2, 0.2]}])] * 10
    result = summarize(list(rows), list(rows))
    assert result["identical_text_rate"]["rate"] == 1.0
    assert result["same_scene_and_flags_rate"]["rate"] == 1.0
    assert result["same_object_count_rate"] == 1.0
    assert result["box_iou_vs_saved"]["median"] == pytest.approx(1.0) and result["label_changes"] == {}


def test_label_change_is_counted_and_named():
    saved = [row("smoke_only")] * 8 + [row("neither")] * 2
    new = [row("smoke_only")] * 8 + [row("smoke_only")] * 2
    result = summarize(new, saved)
    assert result["same_scene_and_flags_rate"]["rate"] == 0.8
    assert result["label_changes"] == {"neither -> smoke_only": 2}


def test_invalid_output_never_counts_as_agreement():
    invalid = {"schema_valid": False, "answer": None, "output_text": "nope"}
    assert same_label_flags(invalid["answer"], row()["answer"]) is False
    assert summarize([invalid], [row()])["same_scene_and_flags_rate"]["rate"] == 0.0


def test_box_agreement_pairs_same_class_only():
    a = {"objects": [{"class": "fire", "bbox_xywh_normalized": [0.5, 0.5, 0.2, 0.2]}]}
    b = {"objects": [{"class": "smoke", "bbox_xywh_normalized": [0.5, 0.5, 0.2, 0.2]}]}
    same_count, ious = box_agreement(a, b)
    assert same_count and ious == []            # no fire box in b to compare with
    b2 = {"objects": [{"class": "fire", "bbox_xywh_normalized": [0.5, 0.5, 0.2, 0.2]}]}
    assert box_agreement(a, b2)[1] == [pytest.approx(1.0)]
    assert box_agreement(a, {"objects": []})[0] is False


def test_bootstrap_rate_bounds_and_constant_input():
    constant = bootstrap_rate([True] * 20, resamples=50)
    assert constant["rate"] == 1.0 and constant["ci95_low"] == 1.0 and constant["ci95_high"] == 1.0
    mixed = bootstrap_rate([True, False] * 10, resamples=400, seed=1)
    assert mixed["ci95_low"] < 0.5 < mixed["ci95_high"] and mixed["rate"] == 0.5
