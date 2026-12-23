from types import SimpleNamespace

import config


def test_settings_read_toml_secrets_before_environment(monkeypatch):
    monkeypatch.setattr(
        config,
        "st",
        SimpleNamespace(
            secrets={
                "OPENROUTER_API_KEY": "test-key-from-secrets",
                "OPENROUTER_MODEL": "provider/primary:free",
                "OPENROUTER_FALLBACK_MODEL": "provider/fallback:free",
                "CREWAI_API_KEY": "crew-secret",
                "CREWAI_LLM_PROVIDER": "openrouter",
                "CREWAI_LLM_MODEL": "provider/crew:free",
                "CHUNK_SIZE": 1200,
                "USE_BM25": False,
            }
        ),
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "environment-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "provider/environment:free")

    settings = config.get_settings()

    assert settings.openrouter_api_key == "test-key-from-secrets"
    assert "test-key-from-secrets" not in repr(settings)
    assert settings.openrouter_model == "provider/primary:free"
    assert settings.openrouter_fallback_model == "provider/fallback:free"
    assert settings.crewai_api_key == "crew-secret"
    assert settings.crewai_llm_model == "provider/crew:free"
    assert "crew-secret" not in repr(settings)
    assert settings.chunk_size == 1200
    assert settings.use_bm25 is False
    assert settings.openrouter_models == [
        "provider/primary:free",
        "provider/fallback:free",
    ]


def test_settings_use_environment_fallback_when_secret_is_absent(monkeypatch):
    monkeypatch.setattr(config, "st", SimpleNamespace(secrets={}))
    monkeypatch.setenv("OPENROUTER_MODEL", "provider/environment:free")

    assert config.get_settings().openrouter_model == "provider/environment:free"


def test_qdrant_settings_are_loaded_and_api_key_is_redacted(monkeypatch):
    monkeypatch.setattr(
        config,
        "st",
        SimpleNamespace(
            secrets={
                "QDRANT_URL": " https://qdrant.example ",
                "QDRANT_API_KEY": " qdrant-secret ",
                "QDRANT_COLLECTION_NAME": " study_materials ",
            }
        ),
    )

    settings = config.get_settings()

    assert settings.qdrant_url == "https://qdrant.example"
    assert settings.qdrant_collection_name == "study_materials"
    assert "qdrant-secret" not in repr(settings)


def test_invalid_toml_setting_reports_setting_name_without_value(monkeypatch):
    monkeypatch.setattr(
        config,
        "st",
        SimpleNamespace(secrets={"CHUNK_SIZE": "not-a-number"}),
    )

    try:
        config.get_settings()
    except ValueError as exc:
        assert str(exc) == "CHUNK_SIZE must be an integer"
    else:
        raise AssertionError("Invalid configuration should be rejected")
