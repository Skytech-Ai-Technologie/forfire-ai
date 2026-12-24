"""Build VLM instruction conversations from validated annotations.

Answers are derived strictly from the YOLO annotations: class labels and
normalized boxes only. No visual property beyond the annotations is described.
"""
from __future__ import annotations

import json
import math
from typing import Any

COORDINATE_DECIMALS = 4
# Largest normalized overshoot of the image edge that is clipped to the edge.
# Larger overshoots mean a genuinely broken box and the record is not built.
CLIP_TOLERANCE = 1e-3

PROMPT = (
    "Inspect this image for visible fire and smoke. Return only a JSON object with "
    "exactly these keys: \"fire_detected\" (boolean), \"smoke_detected\" (boolean), "
    "\"objects\" (array of {\"class\": \"fire\" or \"smoke\", "
    "\"bbox_xywh_normalized\": [x_center, y_center, width, height] with values from 0 to 1}), "
    "and \"scene_label\" (one of \"fire_only\", \"smoke_only\", \"fire_and_smoke\", \"neither\"). "
    "If no fire or smoke is visible, use an empty \"objects\" array. Output no other text."
)

SCENE_LABELS = ("fire_only", "smoke_only", "fire_and_smoke", "neither")
REQUIRED_KEYS = ("fire_detected", "smoke_detected", "objects", "scene_label")


def _round(value: float) -> float:
    return round(value, COORDINATE_DECIMALS)


def clip_box(box: list[float], tolerance: float = CLIP_TOLERANCE) -> tuple[list[float], bool]:
    """Clip a normalized centre-format box to the image.

    Returns ``(box, clipped)``. An overshoot of at most ``tolerance`` is clipped to
    the image edge (annotation rounding noise); a larger one raises ``ValueError``
    because the box is genuinely broken and must not be silently repaired.
    """
    x, y, w, h = box
    x1, y1, x2, y2 = x - w / 2, y - h / 2, x + w / 2, y + h / 2
    overshoot = max(0.0, -x1, -y1, x2 - 1.0, y2 - 1.0)
    if overshoot > tolerance:
        raise ValueError(f"box overshoots the image by {overshoot:.4f} (> {tolerance}): {box}")
    clipped = overshoot > 0.0
    if clipped:
        x1, y1, x2, y2 = max(x1, 0.0), max(y1, 0.0), min(x2, 1.0), min(y2, 1.0)
        return [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], True
    return list(box), False


def build_answer(objects: list[dict], scene: str) -> dict[str, Any]:
    """Build the canonical answer from ``[{"class": ..., "bbox_xywh_normalized": [...]}]``."""
    classes = {obj["class"] for obj in objects}
    answer = {
        "fire_detected": "fire" in classes,
        "smoke_detected": "smoke" in classes,
        "objects": [
            {"class": obj["class"], "bbox_xywh_normalized": [_round(v) for v in clip_box(obj["bbox_xywh_normalized"])[0]]}
            for obj in objects
        ],
        "scene_label": scene,
    }
    return answer


def build_record(entry: dict, objects: list[tuple[str, list[float]]], mapping: dict[str, int]) -> dict:
    """Return one conversation record for a manifest entry.

    ``objects`` is ``[(class_name, [x_center, y_center, width, height]), ...]``.
    Boxes are normalized centre-format in the coordinates of the original image.
    """
    answer = build_answer(
        [{"class": name, "bbox_xywh_normalized": list(box)} for name, box in objects],
        entry["scene_label"],
    )
    return {
        "image": entry["image"],
        "split": entry["split"],
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": entry["image"]},
                    {"type": "text", "text": PROMPT},
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": json.dumps(answer)}]},
        ],
    }


def extract_answer(record: dict) -> dict[str, Any]:
    """Parse the assistant text of a record into the answer dictionary."""
    content = record["messages"][-1]["content"]
    text = content[0]["text"] if isinstance(content, list) else content
    return json.loads(text)


def _is_bool(value: Any) -> bool:
    return isinstance(value, bool)


def validate_answer(answer: Any) -> list[str]:
    """Return a list of schema violations (empty when the answer is valid)."""
    errors: list[str] = []
    if not isinstance(answer, dict):
        return ["answer is not a JSON object"]
    for key in REQUIRED_KEYS:
        if key not in answer:
            errors.append(f"missing required field '{key}'")
    for key in ("fire_detected", "smoke_detected"):
        if key in answer and not _is_bool(answer[key]):
            errors.append(f"'{key}' is not a boolean")
    objects = answer.get("objects")
    if objects is not None and not isinstance(objects, list):
        errors.append("'objects' is not an array")
        objects = None
    for index, obj in enumerate(objects or []):
        if not isinstance(obj, dict):
            errors.append(f"objects[{index}] is not an object")
            continue
        if obj.get("class") not in ("fire", "smoke"):
            errors.append(f"objects[{index}] has an invalid class {obj.get('class')!r}")
        box = obj.get("bbox_xywh_normalized")
        if not isinstance(box, list) or len(box) != 4:
            errors.append(f"objects[{index}] box is not a 4-element list")
            continue
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in box):
            errors.append(f"objects[{index}] box has non-numeric values")
            continue
        x, y, w, h = box
        if not all(0 <= v <= 1 for v in box):
            errors.append(f"objects[{index}] box out of range [0, 1]")
        if w <= 0 or h <= 0:
            errors.append(f"objects[{index}] box has non-positive size")
        elif x - w / 2 < -1e-4 or y - h / 2 < -1e-4 or x + w / 2 > 1 + 1e-4 or y + h / 2 > 1 + 1e-4:
            errors.append(f"objects[{index}] box extends outside the image")
    label = answer.get("scene_label")
    if label is not None and label not in SCENE_LABELS:
        errors.append(f"invalid scene_label {label!r}")
    if not errors:
        # The flags and the scene label must be consistent with the objects.
        classes = {obj["class"] for obj in objects}
        expected = "neither"
        if classes == {"fire"}:
            expected = "fire_only"
        elif classes == {"smoke"}:
            expected = "smoke_only"
        elif classes == {"fire", "smoke"}:
            expected = "fire_and_smoke"
        if label != expected:
            errors.append(f"scene_label {label!r} does not match objects (expected {expected!r})")
        if answer["fire_detected"] != ("fire" in classes):
            errors.append("'fire_detected' is inconsistent with objects")
        if answer["smoke_detected"] != ("smoke" in classes):
            errors.append("'smoke_detected' is inconsistent with objects")
    return errors


def validate_record(record: dict) -> list[str]:
    """Validate the structure of a conversation record and its embedded answer."""
    errors: list[str] = []
    if "image" not in record or not isinstance(record["image"], str):
        errors.append("record has no image path")
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) != 2:
        return errors + ["record must have exactly one user and one assistant message"]
    user, assistant = messages
    if user.get("role") != "user" or assistant.get("role") != "assistant":
        errors.append("message roles must be user then assistant")
    user_parts = user.get("content")
    if not (
        isinstance(user_parts, list)
        and any(p.get("type") == "image" for p in user_parts)
        and any(p.get("type") == "text" for p in user_parts)
    ):
        errors.append("user message must contain an image part and a text part")
    try:
        errors.extend(validate_answer(extract_answer(record)))
    except (json.JSONDecodeError, KeyError, IndexError, TypeError) as error:
        errors.append(f"assistant text is not parseable JSON: {error}")
    return errors
