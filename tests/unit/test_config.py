import pytest

from app.config import Settings, load_settings


@pytest.mark.parametrize("base_url", [
    "http://example.test/v1", "https://user:credential@example.test/v1",
    "https://example.test/v1?token=credential", "https://example.test/v1#credential",
])
def test_rejects_insecure_base_url_without_echoing_credentials(base_url):
    with pytest.raises(ValueError, match="LLM_BASE_URL") as error:
        Settings(llm_api_key="test-key", llm_base_url=base_url)
    assert "credential" not in str(error.value).replace("credentials", "")


def test_load_settings_uses_file_and_prefers_process_environment(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_API_KEY=synthetic-test-key\n"
        "LLM_MODEL=file-model\n"
        "LLM_BASE_URL=https://example.invalid/v1/\n"
        "RERANK_ENABLED=false\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("RERANK_ENABLED", raising=False)
    monkeypatch.setenv("LLM_MODEL", "environment-model")

    settings = load_settings(env_file)

    assert settings.llm_api_key == "synthetic-test-key"
    assert "synthetic-test-key" not in repr(settings)
    assert settings.llm_model == "environment-model"
    assert settings.llm_base_url == "https://example.invalid/v1"
    assert settings.rerank_enabled is False


def test_load_settings_accepts_missing_file(tmp_path, monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("RERANK_ENABLED", raising=False)

    settings = load_settings(tmp_path / "missing.env")

    assert settings.llm_api_key == ""
    assert settings.rerank_enabled is True


def test_load_settings_rejects_invalid_rerank_flag(tmp_path, monkeypatch):
    monkeypatch.setenv("RERANK_ENABLED", "invalid")

    with pytest.raises(ValueError, match="RERANK_ENABLED"):
        load_settings(tmp_path / "missing.env")


@pytest.mark.parametrize("value", ["nan", "1.1", "invalid"])
def test_load_settings_rejects_invalid_retrieval_min_score(tmp_path, monkeypatch, value):
    monkeypatch.setenv("RETRIEVAL_MIN_SCORE", value)

    with pytest.raises(ValueError, match="RETRIEVAL_MIN_SCORE"):
        load_settings(tmp_path / "missing.env")
