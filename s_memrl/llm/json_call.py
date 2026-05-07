from __future__ import annotations

from typing import Any
import json
import re


def extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from strict or fenced LLM output."""
    text = text.strip()
    if not text:
        raise ValueError("Cannot parse JSON from empty text")

    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        value = json.loads(_extract_first_json_span(text))

    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def _extract_first_json_span(text: str) -> str:
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        return fenced.group(1)

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in text")
    return text[start : end + 1]

