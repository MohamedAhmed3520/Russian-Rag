import pytest
import requests
from langchain_core.messages import HumanMessage

import rag.generator as generator
from config import Settings


def test_client_uses_configured_fallback_model(monkeypatch):
    settings = Settings(
        openrouter_api_key="test-key",
        openrouter_model="provider/primary:free",
        openrouter_fallback_model="provider/fallback:free",
    )
    monkeypatch.setattr(generator, "get_settings", lambda: settings)
    requested_models = []

    class Response:
        def __init__(self, status_code, body=None):
            self.status_code = status_code
            self.ok = 200 <= status_code < 300
            self.body = body

        def json(self):
            return self.body

    def post(url, *, json, **kwargs):
        requested_models.append(json["model"])
        if json["model"] == "provider/primary:free":
            return Response(404)
        return Response(200, {"choices": [{"message": {"content": "Answer"}}]})

    monkeypatch.setattr(generator.requests, "post", post)

    response = generator.OpenRouterClient().invoke([HumanMessage(content="Question")])

    assert response.content == "Answer"
    assert requested_models == ["provider/primary:free", "provider/fallback:free"]


def test_invalid_api_key_error_is_actionable_without_exposing_key(monkeypatch):
    secret = "test-key-that-must-not-be-in-errors"
    monkeypatch.setattr(
        generator,
        "get_settings",
        lambda: Settings(
            openrouter_api_key=secret,
            openrouter_model="provider/primary:free",
            openrouter_fallback_model="provider/fallback:free",
        ),
    )

    class Response:
        status_code = 401
        ok = False

    monkeypatch.setattr(generator.requests, "post", lambda *args, **kwargs: Response())

    with pytest.raises(generator.OpenRouterConfigurationError) as error:
        generator.OpenRouterClient().invoke([HumanMessage(content="Question")])

    assert "HTTP 401" in str(error.value)
    assert secret not in str(error.value)


def test_network_error_does_not_leak_request_details(monkeypatch):
    secret = "test-key-that-must-not-be-in-errors"
    monkeypatch.setattr(
        generator,
        "get_settings",
        lambda: Settings(
            openrouter_api_key=secret,
            openrouter_model="provider/primary:free",
            openrouter_fallback_model="",
        ),
    )
    monkeypatch.setattr(
        generator.requests,
        "post",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            requests.RequestException(f"Authorization: Bearer {secret}")
        ),
    )

    with pytest.raises(generator.OpenRouterRequestError) as error:
        generator.OpenRouterClient().invoke([HumanMessage(content="Question")])

    assert secret not in str(error.value)
