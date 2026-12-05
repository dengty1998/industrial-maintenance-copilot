"""Load provider configuration without initializing application services."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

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

    def __post_init__(self):
        try:
            url = urlsplit(self.llm_base_url)
            port = url.port
        except ValueError:
            raise ValueError("Invalid LLM_BASE_URL") from None
        if (
            url.scheme != "https" or not url.hostname or url.username is not None
            or url.password is not None or url.query or url.fragment
            or "\\" in self.llm_base_url or any(char.isspace() for char in self.llm_base_url)
            or port == 0
        ):
            raise ValueError("LLM_BASE_URL requires HTTPS without credentials, query or fragment")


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
