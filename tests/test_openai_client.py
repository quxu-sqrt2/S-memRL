from __future__ import annotations

from dataclasses import dataclass

from s_memrl.config import LLMSettings
from s_memrl.llm.openai_client import OpenAIChatClient


@dataclass
class _FakeMessage:
    content: str


@dataclass
class _FakeChoice:
    message: _FakeMessage


class _FakeUsage:
    def model_dump(self):
        return {"prompt_tokens": 2, "completion_tokens": 3}


@dataclass
class _FakeCompletion:
    content: str

    @property
    def choices(self):
        return [_FakeChoice(_FakeMessage(self.content))]

    @property
    def usage(self):
        return _FakeUsage()


class _FakeCompletions:
    def __init__(self):
        self.calls = 0

    def create(self, **kwargs):  # noqa: ANN003
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("transient 502")
        return _FakeCompletion("ok")


class _FakeChat:
    def __init__(self):
        self.completions = _FakeCompletions()


class _FakeOpenAIClient:
    def __init__(self):
        self.chat = _FakeChat()


def test_openai_chat_client_retries_transient_completion_errors():
    client = OpenAIChatClient.__new__(OpenAIChatClient)
    client._settings = LLMSettings(default_chat_model="fake-model", max_tokens=32)
    client._client = _FakeOpenAIClient()
    client._max_retries = 1
    client._retry_backoff_seconds = 0

    response = client.chat([{"role": "user", "content": "hello"}])

    assert response.content == "ok"
    assert response.model == "fake-model"
    assert response.usage["completion_tokens"] == 3
    assert client._client.chat.completions.calls == 2


def test_llm_settings_resolve_retry_environment(monkeypatch):
    monkeypatch.setenv("S_MEMRL_CHAT_MAX_RETRIES", "9")
    monkeypatch.setenv("S_MEMRL_CHAT_RETRY_BACKOFF_SECONDS", "0.25")
    monkeypatch.setenv("S_MEMRL_MAX_TOKENS", "4096")

    settings = LLMSettings()

    assert settings.resolved_max_retries == 9
    assert settings.resolved_retry_backoff_seconds == 0.25
    assert settings.resolved_max_tokens == 4096
