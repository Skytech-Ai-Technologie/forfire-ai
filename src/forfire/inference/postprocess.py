"""Turn raw model text into a validated answer, without repairing the content.

Parsing is deliberately strict: the text is accepted as JSON if it parses
directly or is wrapped in a Markdown code fence. Nothing is added, reordered
or corrected, so schema failures stay visible in the metrics.
"""
from __future__ import annotations

import json
import re

from ..data.conversations import validate_answer

_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


def extract_json_text(text: str) -> str | None:
    """Return the JSON candidate inside a model answer, or ``None``."""
    stripped = text.strip()
    if not stripped:
        return None
    try:
        json.loads(stripped)
        return stripped
    except json.JSONDecodeError:
        pass
    fenced = _FENCE.match(stripped)
    if fenced:
        return fenced.group(1).strip()
    # JSON followed by trailing prose: keep the longest prefix that parses.
    start = stripped.find("{")
    if start == -1:
        return None
    depth = 0
    for index in range(start, len(stripped)):
        if stripped[index] == "{":
            depth += 1
        elif stripped[index] == "}":
            depth -= 1
            if depth == 0:
                candidate = stripped[start:index + 1]
                try:
                    json.loads(candidate)
                    return candidate
                except json.JSONDecodeError:
                    return None
    return None


def parse_answer(text: str) -> dict:
    """Parse and validate one model answer.

    Returns ``{"json_parsed", "schema_valid, "errors", "answer"}``; ``answer``
    is ``None`` unless the text parses as JSON.
    """
    json_text = extract_json_text(text)
    if json_text is None:
        return {"json_parsed": False, "schema_valid": False, "errors": ["output is not JSON"], "answer": None}
    try:
        answer = json.loads(json_text)
    except json.JSONDecodeError as error:
        return {"json_parsed": False, "schema_valid": False, "errors": [f"JSON error: {error}"], "answer": None}
    errors = validate_answer(answer)
    return {"json_parsed": True, "schema_valid": not errors, "errors": errors, "answer": answer}
