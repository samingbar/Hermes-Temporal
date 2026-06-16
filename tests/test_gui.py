from __future__ import annotations

from temporal_hermes.gui import _api_key_ready, _runtime_config, _split_temporal_address


def test_gui_runtime_config_defaults_to_openai():
    config = _runtime_config({"dryRun": True})

    assert config.model_provider == "openai"
    assert config.translator_config == "configs/translators/openai.py"
    assert config.prover_config == "configs/provers/openai.py"
    assert config.reasoning_model_name == "gpt-5.4-mini"
    assert config.dry_run is True
    assert config.retry_live_side_effects is False
    assert config.max_agent_turns == 12


def test_gui_runtime_config_can_select_deepseek():
    config = _runtime_config({"modelProvider": "deepseek", "dryRun": True})

    assert config.model_provider == "deepseek"
    assert config.translator_config == "configs/translators/deepseek_v4_flash.py"
    assert config.prover_config == "configs/provers/deepseek_v4_flash.py"
    assert config.reasoning_model_name == "deepseek-chat"


def test_gui_runtime_config_can_enable_live_side_effect_retries():
    config = _runtime_config({"dryRun": False, "retryLiveSideEffects": True})

    assert config.retry_live_side_effects is True


def test_gui_runtime_config_can_set_agent_turn_limit():
    config = _runtime_config({"dryRun": True, "maxAgentTurns": 4})

    assert config.max_agent_turns == 4


def test_gui_address_parser_defaults_port():
    assert _split_temporal_address("localhost") == ("localhost", 7233)
    assert _split_temporal_address("127.0.0.1:7233") == ("127.0.0.1", 7233)


def test_gui_api_key_status_uses_provider_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    assert _api_key_ready("openai", {}) is True
    assert _api_key_ready("deepseek", {}) is False
