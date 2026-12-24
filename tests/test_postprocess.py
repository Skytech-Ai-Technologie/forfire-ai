"""Tests for parsing raw model output into a validated answer."""
import pytest

from forfire.inference.postprocess import extract_json_text, parse_answer

GOOD = ('{"fire_detected": true, "smoke_detected": true, "objects": '
        '[{"class": "fire", "bbox_xywh_normalized": [0.5, 0.5, 0.2, 0.2]}, '
        '{"class": "smoke", "bbox_xywh_normalized": [0.4, 0.3, 0.3, 0.2]}], '
        '"scene_label": "fire_and_smoke"}')


def valid(answer):
    return parse_answer(answer)["schema_valid"]


def test_plain_json_is_parsed():
    result = parse_answer(GOOD)
    assert result["json_parsed"] and result["schema_valid"] and result["answer"]["scene_label"] == "fire_and_smoke"


def test_markdown_fence_is_parsed():
    assert parse_answer("```json\n" + GOOD + "\n```")["schema_valid"]
    assert parse_answer("```\n" + GOOD + "```")["json_parsed"]


def test_json_followed_by_prose_is_parsed():
    assert parse_answer(GOOD + "\n\nThis image shows fire.")["schema_valid"]


@pytest.mark.parametrize("text", [
    "",
    "There is no fire here.",
    "Sure, here is the JSON you asked for:",
    "{\"fire_detected\": true,",
    "```json\n{\"a\": 1\n```",
    "}{",
])
def test_unparseable_output_is_not_repaired(text):
    result = parse_answer(text)
    assert result["json_parsed"] is False and result["answer"] is None and result["errors"]


def test_parsed_but_invalid_json_is_flagged():
    result = parse_answer('{"fire_detected": "yes"}')
    assert result["json_parsed"] and not result["schema_valid"]
    assert "missing required field 'objects'" in result["errors"]


def test_extract_json_text_returns_none_or_string():
    assert extract_json_text("no json") is None
    assert extract_json_text("  " + GOOD + "  ") == GOOD.strip()


def test_valid_but_wrong_types():
    answer = '{"fire_detected": true, "smoke_detected": false, "objects": "none", "scene_label": "fire_and_smoke"}'
    assert not valid(answer)
    assert valid(GOOD)
