from __future__ import annotations

from temporal_hermes.activities import _build_auxiliary_llm_config
from temporal_hermes.start_workflow import build_parser, _runtime_config


def test_cli_defaults_to_openai_provider():
    args = build_parser().parse_args(
        ["verify-step", "--dry-run", "Prove that 2 + 2 = 4."]
    )
    config = _runtime_config(args)

    assert config.model_provider == "openai"
    assert config.translator_config == "configs/translators/openai.py"
    assert config.prover_config == "configs/provers/openai.py"
    assert config.reasoning_model_name == "gpt-5.4-mini"
    assert config.auxiliary_model_name == "gpt-5.4-mini"
    assert config.retry_live_side_effects is False
    assert config.max_agent_turns == 12


def test_cli_can_select_deepseek_provider():
    args = build_parser().parse_args(
        [
            "verify-step",
            "--model-provider",
            "deepseek",
            "--dry-run",
            "Prove that 2 + 2 = 4.",
        ]
    )
    config = _runtime_config(args)

    assert config.model_provider == "deepseek"
    assert config.translator_config == "configs/translators/deepseek_v4_flash.py"
    assert config.prover_config == "configs/provers/deepseek_v4_flash.py"
    assert config.reasoning_model_name == "deepseek-chat"


def test_cli_can_enable_live_side_effect_retries():
    args = build_parser().parse_args(
        [
            "verify-step",
            "--retry-live-side-effects",
            "Prove that 2 + 2 = 4.",
        ]
    )
    config = _runtime_config(args)

    assert config.retry_live_side_effects is True


def test_cli_can_set_agent_turn_limit():
    args = build_parser().parse_args(
        [
            "verify-step",
            "--max-agent-turns",
            "4",
            "Prove that 2 + 2 = 4.",
        ]
    )
    config = _runtime_config(args)

    assert config.max_agent_turns == 4


def test_openai_auxiliary_config_uses_openai_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    args = build_parser().parse_args(
        ["verify-step", "--dry-run", "Prove that 2 + 2 = 4."]
    )
    config = _runtime_config(args)

    auxiliary_config = _build_auxiliary_llm_config(config)

    assert auxiliary_config["model_path"] == "gpt-5.4-mini"
    assert auxiliary_config["api_key"] == "test-key"
    assert auxiliary_config["base_url"] == "https://api.openai.com/v1"
    assert auxiliary_config["model_args"]["reasoning_effort"] == "medium"
