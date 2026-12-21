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
