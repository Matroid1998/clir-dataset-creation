"""Provider refusals must stop one candidate without stopping the expansion."""

import threading
from unittest.mock import Mock

import engine
import pytest


@pytest.mark.parametrize(
    ("endpoint", "status", "response"),
    [
        (
            engine.CHAT,
            403,
            {"error": {"code": 403, "message": "Gemini blocked the request: SAFETY."}},
        ),
        (engine.CHAT, 200, {"choices": [{"finish_reason": "content_filter", "message": {}}]}),
        (engine.CHAT, 200, {"choices": [{"message": {"refusal": "I cannot help with that."}}]}),
        (
            engine.OPENROUTER_DECISIONS_URL,
            403,
            {"error": {"code": 403, "message": "moderation denial"}},
        ),
    ],
)
def test_provider_refusal_is_terminal_and_cached(tmp_path, monkeypatch, endpoint, status, response):
    monkeypatch.setattr(engine, "TLS", threading.local())
    monkeypatch.setenv("PATENT_QA_ENGINE_DB", str(tmp_path / "journal.sqlite"))
    monkeypatch.setenv("QA4000_BUDGET_USD", "1")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture")
    engine.connection()
    post = Mock(
        return_value=Mock(status_code=status, ok=status == 200, headers={}, json=lambda: response)
    )
    monkeypatch.setattr(engine.TLS.session, "post", post)
    model = (
        engine.family_pairs.MODEL if endpoint == engine.OPENROUTER_DECISIONS_URL else engine.GRADER
    )
    body = {"model": model}

    def candidate(candidate, mode):
        engine.request("test", endpoint, body)

    monkeypatch.setattr(engine, "_evaluate", candidate)
    for _ in range(2):
        assert engine.evaluate({}) == {"status": "rejected", "reason": "excluded_subject"}
    assert post.call_count == 1


def test_invalid_credentials_are_fatal(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "TLS", threading.local())
    monkeypatch.setenv("PATENT_QA_ENGINE_DB", str(tmp_path / "journal.sqlite"))
    monkeypatch.setenv("QA4000_BUDGET_USD", "1")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture")
    engine.connection()
    response = Mock(
        status_code=403,
        ok=False,
        headers={},
        json=lambda: {"error": {"message": "Key lacks access."}},
    )
    monkeypatch.setattr(engine.TLS.session, "post", Mock(return_value=response))
    with pytest.raises(engine.ProviderUnavailable, match="403"):
        engine.request("test", engine.CHAT, {"model": engine.GRADER})
