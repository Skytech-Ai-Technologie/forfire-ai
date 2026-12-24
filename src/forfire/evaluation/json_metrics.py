"""Structured-output quality metrics: how well the model obeys the answer schema."""
from __future__ import annotations

from collections import Counter

from ..inference.postprocess import parse_answer
from .detection_metrics import boxes_in_range

HALLUCINATION = "objects predicted where the ground truth has none for that class"


def json_metrics(truth_answers: list[dict], output_texts: list[str]) -> dict:
    """Parse every raw output and summarize JSON and schema quality.

    Nothing is repaired: each output is parsed as given and every failure is
    counted under the first failing criterion.
    """
    n = len(output_texts)
    parsed = [parse_answer(text) for text in output_texts]
    json_ok = sum(1 for p in parsed if p["json_parsed"])
    schema_ok = sum(1 for p in parsed if p["schema_valid"])
    missing = Counter()
    invalid_class = out_of_range = 0
    for p in parsed:
        for error in p["errors"]:
            if error.startswith("missing required field"):
                missing[error.split("'")[1]] += 1
    for answer in [p["answer"] for p in parsed if p["answer"] is not None]:
        objects = answer.get("objects")
        if not isinstance(objects, list):
            continue
        for obj in objects:
            if not isinstance(obj, dict) or obj.get("class") not in ("fire", "smoke"):
                invalid_class += 1
                continue
            box = obj.get("bbox_xywh_normalized")
            valid, invalid = boxes_in_range({"objects": [obj]})
            out_of_range += invalid
    hallucinated_images = 0
    hallucinated_objects = 0
    for truth, p in zip(truth_answers, parsed):
        answer = p["answer"]
        if not isinstance(answer, dict) or not isinstance(answer.get("objects"), list):
            continue
        truth_classes = {o.get("class") for o in truth.get("objects", [])}
        flagged = False
        for obj in answer["objects"]:
            if isinstance(obj, dict) and obj.get("class") not in truth_classes:
                hallucinated_objects += 1
                flagged = True
        hallucinated_images += flagged
    return {
        "n": n,
        "json_parse_rate": json_ok / n if n else None,
        "schema_valid_rate": schema_ok / n if n else None,
        "unparseable_outputs": n - json_ok,
        "invalid_schema_outputs": json_ok - schema_ok,
        "missing_fields": dict(missing),
        "objects_with_invalid_class": invalid_class,
        "boxes_out_of_range": out_of_range,
        "hallucination_definition": HALLUCINATION,
        "images_with_hallucinated_class": hallucinated_images,
        "hallucinated_objects": hallucinated_objects,
        "error_examples": [p["errors"][:3] for p in parsed if p["errors"]][:10],
    }
