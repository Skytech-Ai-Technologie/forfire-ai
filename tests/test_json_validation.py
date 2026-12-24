"""Tests for the canonical answer schema and conversation record validation."""
import json

import pytest

from forfire.data.conversations import (
    PROMPT,
    SCENE_LABELS,
    build_answer,
    build_record,
    clip_box,
    extract_answer,
    validate_answer,
    validate_record,
)

FIRE = [0.5, 0.43, 0.21, 0.30]
SMOKE = [0.2, 0.85, 0.3, 0.2]


def objects(*specs):
    return [{"class": name, "bbox_xywh_normalized": list(box)} for name, box in specs]


def entry(scene="fire_only", image="images/train/a.jpg"):
    return {"image": image, "split": "train", "scene_label": scene}


def test_answer_schema_and_types():
    answer = build_answer(objects(("fire", FIRE)), "fire_only")
    assert list(answer) == ["fire_detected", "smoke_detected", "objects", "scene_label"]
    assert answer["fire_detected"] is True and answer["smoke_detected"] is False
    assert answer["objects"] == [{"class": "fire", "bbox_xywh_normalized": FIRE}]
    assert json.dumps(answer)


def test_negative_image_has_empty_objects():
    answer = build_answer([], "neither")
    assert answer["objects"] == [] and answer["scene_label"] == "neither"
    assert validate_answer(answer) == []


def test_coordinates_are_kept_as_annotated():
    answer = build_answer(objects(("smoke", SMOKE)), "smoke_only")
    assert answer["objects"][0]["bbox_xywh_normalized"] == [0.2, 0.85, 0.3, 0.2]


def test_record_structure_matches_installed_vlm_schema():
    record = build_record(entry(), [("fire", FIRE)], {"fire": 1, "smoke": 0})
    user, assistant = record["messages"]
    assert record["image"] == "images/train/a.jpg"
    assert user["role"] == "user"
    assert user["content"][0] == {"type": "image", "image": "images/train/a.jpg"}
    assert user["content"][1]["type"] == "text" and user["content"][1]["text"] == PROMPT
    assert assistant["role"] == "assistant"
    text = assistant["content"][0]["text"]
    assert validate_record(record) == []
    assert extract_answer(record) == json.loads(text)


@pytest.mark.parametrize("scene", SCENE_LABELS)
def test_every_scene_label_round_trips(scene):
    specs = {
        "fire_only": [("fire", FIRE)],
        "smoke_only": [("smoke", SMOKE)],
        "fire_and_smoke": [("fire", FIRE), ("smoke", SMOKE)],
        "neither": [],
    }[scene]
    record = build_record(entry(scene), specs, {"fire": 1, "smoke": 0})
    assert validate_record(record) == []
    assert extract_answer(record)["scene_label"] == scene


def test_answer_text_never_contains_unannotated_reasoning():
    record = build_record(entry(), [("fire", FIRE)], {"fire": 1, "smoke": 0})
    text = record["messages"][1]["content"][0]["text"].lower()
    for banned in ("wind", "severity", "spread", "distance", "confidence", "cause", "clear sky", "severity"):
        assert banned not in text


@pytest.mark.parametrize(
    "mutation, fragment",
    [
        (lambda a: a.pop("fire_detected"), "missing required field 'fire_detected'"),
        (lambda a: a.pop("objects"), "missing required field 'objects'"),
        (lambda a: a.__setitem__("fire_detected", "yes"), "not a boolean"),
        (lambda a: a.__setitem__("objects", {}), "'objects' is not an array"),
        (lambda a: a["objects"][0].__setitem__("class", "flame"), "invalid class"),
        (lambda a: a["objects"][0].__setitem__("bbox_xywh_normalized", [0.5, 0.5, 0.2]), "4-element list"),
        (lambda a: a["objects"][0].__setitem__("bbox_xywh_normalized", [0.5, 0.5, "a", 0.2]), "non-numeric"),
        (lambda a: a["objects"][0].__setitem__("bbox_xywh_normalized", [0.5, float("nan"), 0.2, 0.2]), "non-numeric"),
        (lambda a: a["objects"][0].__setitem__("bbox_xywh_normalized", [1.4, 0.5, 0.2, 0.2]), "out of range"),
        (lambda a: a["objects"][0].__setitem__("bbox_xywh_normalized", [0.5, 0.5, 0.0, 0.2]), "non-positive"),
        (lambda a: a["objects"][0].__setitem__("bbox_xywh_normalized", [0.5, 0.5, -0.2, 0.2]), "non-positive"),
        (lambda a: a["objects"][0].__setitem__("bbox_xywh_normalized", [0.05, 0.5, 0.2, 0.2]), "extends outside"),
        (lambda a: a.__setitem__("scene_label", "maybe_fire"), "invalid scene_label"),
        (lambda a: a.__setitem__("scene_label", "neither"), "does not match objects"),
        (lambda a: a.__setitem__("smoke_detected", True), "'smoke_detected' is inconsistent"),
    ],
)
def test_invalid_answers_are_rejected(mutation, fragment):
    answer = build_answer(objects(("fire", FIRE)), "fire_only")
    mutation(answer)
    errors = validate_answer(answer)
    assert errors and any(fragment in e for e in errors), errors


def test_non_object_answer_is_rejected():
    assert validate_answer([1, 2]) == ["answer is not a JSON object"]


def test_record_with_unparseable_assistant_text_is_rejected():
    record = build_record(entry(), [("fire", FIRE)], {"fire": 1, "smoke": 0})
    record["messages"][1]["content"][0]["text"] = "Sure! Here is the JSON: {...}"
    errors = validate_record(record)
    assert any("not parseable JSON" in e for e in errors)


def test_record_without_image_part_is_rejected():
    record = build_record(entry(), [("fire", FIRE)], {"fire": 1, "smoke": 0})
    record["messages"][0]["content"] = [{"type": "text", "text": PROMPT}]
    assert any("image part" in e for e in validate_record(record))


def test_one_pixel_overshoot_is_clipped_to_the_edge():
    box, clipped = clip_box([0.0005, 0.5, 0.002, 0.2])    # left edge at -0.0005
    assert clipped and box[0] - box[2] / 2 == pytest.approx(0.0)
    box, clipped = clip_box([0.5, 0.9995, 0.2, 0.002])    # bottom edge at 1.0005
    assert clipped and box[1] + box[3] / 2 == pytest.approx(1.0)


def test_overshoot_beyond_tolerance_is_refused():
    with pytest.raises(ValueError, match="overshoots the image"):
        clip_box([0.01, 0.5, 0.2, 0.2])
    assert clip_box([0.5, 0.5, 0.2, 0.2]) == ([0.5, 0.5, 0.2, 0.2], False)


def test_answer_with_tiny_overshoot_is_valid_after_clipping():
    record = build_record(entry(), [("fire", [0.0004, 0.5, 0.002, 0.2])], {"fire": 1, "smoke": 0})
    assert validate_record(record) == []
    x, y, w, h = extract_answer(record)["objects"][0]["bbox_xywh_normalized"]
    assert x - w / 2 == pytest.approx(0.0) and 0 < w <= 0.002
