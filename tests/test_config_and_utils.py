from __future__ import annotations

from pathlib import Path

from s_memrl.config import load_settings
from s_memrl.llm import extract_json_object
from s_memrl.utils import append_jsonl, read_jsonl


def test_load_default_settings():
    settings = load_settings()
    assert settings.llm.default_chat_model == "gpt-4o"
    assert settings.experiment.roles == ("Planner", "Coder", "Reviewer")


def test_extract_json_object_from_fenced_text():
    parsed = extract_json_object('prefix\n```json\n{"agents": {"planner": 1}}\n```\nsuffix')
    assert parsed == {"agents": {"planner": 1}}


def test_jsonl_round_trip(tmp_path: Path):
    path = tmp_path / "logs" / "records.jsonl"
    append_jsonl(path, {"b": 2, "a": 1})
    append_jsonl(path, {"c": 3})
    assert read_jsonl(path) == [{"a": 1, "b": 2}, {"c": 3}]

