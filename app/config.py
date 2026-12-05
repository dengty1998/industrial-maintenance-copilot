"""Load provider configuration without initializing application services."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values


_PROJECT_ENV = Path(__file__).resolve().parents[1] / ".env"


@dataclass(frozen=True)
class Settings:
    llm_api_key: str = field(repr=False)
    llm_base_url: str = "https://api.siliconflow.cn/v1"
    llm_model: str = "deepseek-ai/DeepSeek-V3.2"
    embedding_model: str = "Qwen/Qwen3-Embedding-0.6B"
    rerank_model: str = "Qwen/Qwen3-Reranker-0.6B"
    rerank_enabled: bool = True
    retrieval_min_score: float = 0.50


def load_settings(env_file: Path = _PROJECT_ENV) -> Settings:
    """Read settings with process environment taking precedence over the file."""
    file_values = dotenv_values(env_file, interpolate=False) if env_file.is_file() else {}

    def read(name: str, default: str = "") -> str:
        return (os.environ.get(name, file_values.get(name, default)) or "").strip()

    defaults = Settings(llm_api_key="")
    enabled = read("RERANK_ENABLED", "true").lower()
    if enabled not in {"true", "false", "1", "0"}:
        raise ValueError("RERANK_ENABLED must be true, false, 1, or 0")
    try:
        min_score = float(read("RETRIEVAL_MIN_SCORE", str(defaults.retrieval_min_score)))
    except ValueError:
        raise ValueError("RETRIEVAL_MIN_SCORE must be a number between -1 and 1") from None
    if not -1 <= min_score <= 1:
        raise ValueError("RETRIEVAL_MIN_SCORE must be a number between -1 and 1")

    return Settings(
        llm_api_key=read("LLM_API_KEY"),
        llm_base_url=read("LLM_BASE_URL", defaults.llm_base_url).rstrip("/"),
        llm_model=read("LLM_MODEL", defaults.llm_model),
        embedding_model=read("EMBEDDING_MODEL", defaults.embedding_model),
        rerank_model=read("RERANK_MODEL", defaults.rerank_model),
        rerank_enabled=enabled in {"true", "1"},
        retrieval_min_score=min_score,
    )
