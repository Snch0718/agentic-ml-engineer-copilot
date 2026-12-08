
import pytest

from app.llm.client import ask_model


def test_mock_provider_returns_response(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mock")

    response = ask_model("Explain machine learning.")

    assert "MOCK LLM RESPONSE" in response
    assert "Explain machine learning." in response


def test_empty_prompt_raises_error():
    with pytest.raises(ValueError):
        ask_model("")


def test_unsupported_provider_raises_error(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "unknown")

    with pytest.raises(ValueError):
        ask_model("Hello")
