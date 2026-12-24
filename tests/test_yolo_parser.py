"""Tests for YOLO label parsing and class mapping."""
import pytest

from forfire.data.annotations import (
    ClassMappingError,
    parse_label_text,
    read_class_names,
    resolve_class_mapping,
    scene_label,
)

IDS = {0, 1}


def test_parses_valid_lines():
    result = parse_label_text("1 0.5 0.5 0.2 0.3\n0 0.1 0.9 0.05 0.05\n", IDS, 1e-3)
    assert result.ok
    assert [o.class_id for o in result.objects] == [1, 0]
    assert result.objects[0].box.width == pytest.approx(0.2)


def test_empty_text_is_not_an_error():
    result = parse_label_text("", IDS, 1e-3)
    assert result.ok and result.objects == []


def test_blank_lines_are_ignored():
    assert parse_label_text("\n\n  \n", IDS, 1e-3).objects == []


@pytest.mark.parametrize(
    "line, fragment",
    [
        ("1 0.5 0.5 0.2", "expected 5 fields"),
        ("1 0.5 0.5 0.2 0.3 0.4", "expected 5 fields"),
        ("1 a 0.5 0.2 0.3", "non-numeric"),
        ("7 0.5 0.5 0.2 0.3", "unknown class id 7"),
        ("1 0.5 0.5 0 0.3", "non-positive"),
        ("1 0.5 0.5 0.2 -0.3", "non-positive"),
        ("1 nan 0.5 0.2 0.3", "non-finite"),
        ("1 1.4 0.5 0.2 0.3", "centre outside"),
        ("1 0.5 0.5 2.0 0.3", "width/height exceeds 1"),
        ("1 0.05 0.5 0.2 0.3", "extends outside"),
    ],
)
def test_invalid_lines_are_reported(line, fragment):
    result = parse_label_text(line, IDS, 1e-3)
    assert not result.ok and result.objects == []
    assert fragment in result.errors[0]


def test_tolerance_allows_tiny_overshoot():
    result = parse_label_text("1 0.004 0.5 0.008 0.3", IDS, 1e-3)
    assert result.ok


def test_valid_and_invalid_lines_are_separated():
    result = parse_label_text("1 0.5 0.5 0.2 0.3\n1 bad\n", IDS, 1e-3)
    assert len(result.objects) == 1 and len(result.errors) == 1


def test_read_class_names_from_dict(tmp_path):
    path = tmp_path / "dataset.yaml"
    path.write_text("names:\n  0: smoke\n  1: fire\n", encoding="utf-8")
    assert read_class_names(path) == {0: "smoke", 1: "fire"}


def test_read_class_names_from_list(tmp_path):
    path = tmp_path / "dataset.yaml"
    path.write_text("names: ['Fire', 'Smoke']\n", encoding="utf-8")
    assert read_class_names(path) == {0: "Fire", 1: "Smoke"}


def test_mapping_matches_regardless_of_order():
    assert resolve_class_mapping({0: "smoke", 1: "fire"}, {"fire": 1, "smoke": 0}) == {
        "fire": 1,
        "smoke": 0,
    }
    assert resolve_class_mapping({0: "Fire", 1: "Smoke"}, {"fire": 0, "smoke": 1}) == {
        "fire": 0,
        "smoke": 1,
    }


def test_mapping_conflict_is_rejected():
    # The classic 0=fire assumption is wrong for this dataset and must fail loudly.
    with pytest.raises(ClassMappingError, match="conflict"):
        resolve_class_mapping({0: "smoke", 1: "fire"}, {"fire": 0, "smoke": 1})


def test_mapping_rejects_same_id_and_ambiguity():
    # 'flame' is accepted only because the config explicitly assigns it an id;
    # both targets landing on one id is still an error.
    with pytest.raises(ClassMappingError, match="same class id"):
        resolve_class_mapping({0: "flame"}, {"fire": 0, "smoke": 0})
    with pytest.raises(ClassMappingError, match="several classes"):
        resolve_class_mapping({0: "fire", 1: "Fire"}, {"fire": 0, "smoke": 2})


def test_unrecognizable_name_needs_a_valid_configured_id():
    assert resolve_class_mapping({0: "flame", 1: "smoke"}, {"fire": 0, "smoke": 1}) == {
        "fire": 0,
        "smoke": 1,
    }
    with pytest.raises(ClassMappingError, match="does not exist"):
        resolve_class_mapping({0: "flame", 1: "smoke"}, {"fire": 5, "smoke": 1})


def test_scene_label_derived_from_objects():
    from forfire.data.annotations import Annotation, Box

    mapping = {"fire": 1, "smoke": 0}
    fire = Annotation(1, Box(0.5, 0.5, 0.1, 0.1))
    smoke = Annotation(0, Box(0.5, 0.5, 0.1, 0.1))
    assert scene_label([], mapping) == "neither"
    assert scene_label([fire], mapping) == "fire_only"
    assert scene_label([smoke], mapping) == "smoke_only"
    assert scene_label([smoke, fire], mapping) == "fire_and_smoke"
