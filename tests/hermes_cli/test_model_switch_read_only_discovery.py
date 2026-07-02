"""Regression tests for read-only provider inventory discovery."""

from __future__ import annotations

from pathlib import Path

from hermes_cli.model_switch import list_authenticated_providers


def _isolate_home(monkeypatch, tmp_path: Path) -> Path:
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HOME", str(home))
    for key in (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_TOKEN",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "CEREBRAS_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    (home / "config.yaml").write_text(
        "model:\n  provider: openrouter\n  default: test-model\n",
        encoding="utf-8",
    )
    return home


def _stub_provider_network(monkeypatch, *, providers: set[str]) -> None:
    monkeypatch.setattr(
        "agent.models_dev.fetch_models_dev",
        lambda: {provider: {"env": []} for provider in providers},
    )
    monkeypatch.setattr("hermes_cli.models.cached_provider_model_ids", lambda provider: [])
    monkeypatch.setattr("hermes_cli.models.clear_provider_models_cache", lambda: None)
    monkeypatch.setattr("hermes_cli.models.get_curated_nous_model_ids", lambda: [])
    monkeypatch.setattr("hermes_cli.models.fetch_ollama_cloud_models", lambda: [])


def test_list_authenticated_providers_reads_dotenv_without_creating_auth_json(monkeypatch, tmp_path):
    """Picker discovery must not auto-seed dotenv API keys into auth.json."""
    home = _isolate_home(monkeypatch, tmp_path)
    (home / ".env").write_text("CEREBRAS_API_KEY=fake-cerebras-key\n", encoding="utf-8")
    _stub_provider_network(monkeypatch, providers={"cerebras"})

    rows = list_authenticated_providers(current_provider="openrouter", max_models=3)

    assert any(row["slug"] == "cerebras" for row in rows)
    assert not (home / "auth.json").exists()


def test_anthropic_external_credentials_are_not_picker_auth_without_explicit_config(monkeypatch, tmp_path):
    """External Claude credentials alone must not create a runtime-failing picker row."""
    home = _isolate_home(monkeypatch, tmp_path)
    _stub_provider_network(monkeypatch, providers={"anthropic"})
    monkeypatch.setattr(
        "agent.anthropic_adapter.read_hermes_oauth_credentials",
        lambda: {"accessToken": "fake-access", "refreshToken": "fake-refresh"},
    )
    monkeypatch.setattr("agent.anthropic_adapter.read_claude_code_credentials", lambda: None)

    rows = list_authenticated_providers(current_provider="openrouter", max_models=3)

    assert all(row["slug"] != "anthropic" for row in rows)
    assert not (home / "auth.json").exists()
