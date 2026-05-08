from __future__ import annotations

from pathlib import Path
import sys


VENDORED_MEMRL = Path(__file__).resolve().parents[1] / "vendor" / "memrl"
if str(VENDORED_MEMRL) not in sys.path:
    sys.path.insert(0, str(VENDORED_MEMRL))

from memrl.bigcodebench_eval.bcb_adapter import extract_code_from_response
from memrl.configs.config import MempConfig
from memrl.run.bcb_runner import BCBSelection
from memrl.run.social_bcb_runner import SocialBCBRunner


class _FakeLLM:
    def generate(self, messages, **kwargs):  # noqa: ANN001, ANN003
        system = messages[0]["content"]
        if "You are the Planner" in system:
            return "- preserve the signature\n- return one"
        if "You are the Coder" in system:
            return "```python\ndef task_func():\n    return 0\n```"
        if "You are the Reviewer" in system:
            return "```python\ndef task_func():\n    return 1\n```"
        raise AssertionError("unexpected role prompt")


def test_social_bcb_runner_returns_final_code_block_first(tmp_path: Path):
    runner = SocialBCBRunner(
        root=VENDORED_MEMRL,
        selection=BCBSelection(),
        llm=_FakeLLM(),
        memory_service=None,
        output_dir=str(tmp_path),
        model_name="fake",
        retrieve_k=0,
        bcb_repo=str(VENDORED_MEMRL / "3rdparty" / "bigcodebench-main"),
    )

    raw = runner._generate_raw("Write task_func.", memory_context="")

    assert extract_code_from_response(raw) == "def task_func():\n    return 1"
    assert "[S-MEMRL MULTI-AGENT TRACE]" in raw
    assert "[PLANNER]" in raw
    assert "[CODER]" in raw
    assert "[REVIEWER]" in raw


def test_vendored_memrl_config_expands_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("S_MEMRL_CHAT_MODEL", "gpt-test")

    cfg = MempConfig.from_yaml(str(VENDORED_MEMRL / "configs" / "social_bcb_config.yaml"))

    assert cfg.llm.api_key == "test-key"
    assert cfg.llm.base_url == "https://example.test/v1"
    assert cfg.llm.model == "gpt-test"
    assert cfg.embedding.api_key == "test-key"
