from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import os


@dataclass(frozen=True)
class LLMSettings:
    base_url_env: str = "OPENAI_BASE_URL"
    api_key_env: str = "OPENAI_API_KEY"
    chat_model_env: str = "S_MEMRL_CHAT_MODEL"
    max_tokens_env: str = "S_MEMRL_MAX_TOKENS"
    max_retries_env: str = "S_MEMRL_CHAT_MAX_RETRIES"
    retry_backoff_env: str = "S_MEMRL_CHAT_RETRY_BACKOFF_SECONDS"
    default_base_url: str = "https://az.gptplus5.com/v1"
    default_chat_model: str = "gpt-4o"
    temperature: float = 0.2
    max_tokens: int = 1200
    max_retries: int = 6
    retry_backoff_seconds: float = 2.0

    @property
    def base_url(self) -> str:
        return os.getenv(self.base_url_env, self.default_base_url)

    @property
    def api_key(self) -> str | None:
        return os.getenv(self.api_key_env)

    @property
    def chat_model(self) -> str:
        return os.getenv(self.chat_model_env, self.default_chat_model)

    @property
    def resolved_max_tokens(self) -> int:
        raw = os.getenv(self.max_tokens_env)
        return self.max_tokens if raw is None else int(raw)

    @property
    def resolved_max_retries(self) -> int:
        raw = os.getenv(self.max_retries_env)
        return self.max_retries if raw is None else int(raw)

    @property
    def resolved_retry_backoff_seconds(self) -> float:
        raw = os.getenv(self.retry_backoff_env)
        return self.retry_backoff_seconds if raw is None else float(raw)


@dataclass(frozen=True)
class MemorySettings:
    backend: str = "sqlite"
    path: str = "results/dev/memory.sqlite"
    top_k: int = 3
    experience_char_limit: int = 800


@dataclass(frozen=True)
class RetrievalSettings:
    alpha: float = 0.45
    epsilon: float = 0.05
    q_floor: float | None = -0.8


@dataclass(frozen=True)
class LambdaSchedulerSettings:
    mode: str = "dynamic"
    min_lambda: float = 0.2
    max_lambda: float = 0.85


@dataclass(frozen=True)
class UpdateSettings:
    lr_private: float = 0.3
    lr_social: float = 0.3
    promote_social_threshold: float = 0.75
    promote_min_visits: int = 3
    demote_social_threshold: float = -0.4


@dataclass(frozen=True)
class CriticSettings:
    model: str = "gpt-4o"
    temperature: float = 0.0
    max_retries: int = 2


@dataclass(frozen=True)
class ExperimentSettings:
    language: str = "en"
    max_turns: int = 4
    roles: tuple[str, ...] = ("Planner", "Coder", "Reviewer")


@dataclass(frozen=True)
class Settings:
    llm: LLMSettings = field(default_factory=LLMSettings)
    memory: MemorySettings = field(default_factory=MemorySettings)
    retrieval: RetrievalSettings = field(default_factory=RetrievalSettings)
    lambda_scheduler: LambdaSchedulerSettings = field(default_factory=LambdaSchedulerSettings)
    update: UpdateSettings = field(default_factory=UpdateSettings)
    critic: CriticSettings = field(default_factory=CriticSettings)
    experiment: ExperimentSettings = field(default_factory=ExperimentSettings)


def load_settings(path: str | Path = "configs/s_memrl.default.yaml") -> Settings:
    raw = _load_yaml(Path(path))
    return Settings(
        llm=_build_dataclass(LLMSettings, raw.get("llm", {})),
        memory=_build_dataclass(MemorySettings, raw.get("memory", {})),
        retrieval=_build_dataclass(RetrievalSettings, raw.get("retrieval", {})),
        lambda_scheduler=_build_dataclass(
            LambdaSchedulerSettings, raw.get("lambda_scheduler", {})
        ),
        update=_build_dataclass(UpdateSettings, raw.get("update", {})),
        critic=_build_dataclass(CriticSettings, raw.get("critic", {})),
        experiment=_build_experiment(raw.get("experiment", {})),
    )


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to load S-MemRL settings") from exc

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Settings file must contain a YAML mapping: {path}")
    return data


def _build_dataclass(cls: type[Any], values: dict[str, Any]) -> Any:
    if not isinstance(values, dict):
        raise ValueError(f"Expected mapping for {cls.__name__}")
    allowed = set(cls.__dataclass_fields__.keys())
    unknown = set(values) - allowed
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(f"Unknown settings for {cls.__name__}: {names}")
    return cls(**values)


def _build_experiment(values: dict[str, Any]) -> ExperimentSettings:
    if not isinstance(values, dict):
        raise ValueError("Expected mapping for ExperimentSettings")
    values = dict(values)
    if "roles" in values:
        values["roles"] = tuple(values["roles"])
    return _build_dataclass(ExperimentSettings, values)
