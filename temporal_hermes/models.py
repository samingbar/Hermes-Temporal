from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class HermesRuntimeConfig:
    """Runtime knobs shared by the Temporal workflows and activities."""

    lean_server_config: str = "configs/lean4_server.py"
    translator_config: str = "configs/translators/openai.py"
    prover_config: str = "configs/provers/openai.py"
    model_provider: str = "openai"
    reasoning_model_name: str = "gpt-5.4-mini"
    auxiliary_model_name: str = "gpt-5.4-mini"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key_env: str = "OPENAI_API_KEY"
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_api_key_env: str = "DEEPSEEK_API_KEY"
    reasoning_effort: str | None = "medium"
    embedding_model_name: str = "Qwen/Qwen3-Embedding-0.6B"
    user_id: str = "temporal-hermes"
    use_memory: bool = False
    dry_run: bool = False
    workflow_timeout_seconds: int = 1800
    activity_timeout_seconds: int = 1500
    max_attempts: int = 2
    retry_live_side_effects: bool = False
    max_recursion_limit: int = 100
    max_agent_turns: int = 12


@dataclass
class HermesStepInput:
    proof_step: str
    config: HermesRuntimeConfig = field(default_factory=HermesRuntimeConfig)


@dataclass
class HermesProblemInput:
    problem: str
    config: HermesRuntimeConfig = field(default_factory=HermesRuntimeConfig)


@dataclass
class HermesAgentPromptInput:
    problem: str
    config: HermesRuntimeConfig = field(default_factory=HermesRuntimeConfig)


@dataclass
class HermesAgentPromptResult:
    problem: str
    prompt: str
    mode: str


@dataclass
class HermesToolRequest:
    request_id: str
    proof_step: str


@dataclass
class HermesAgentTurnInput:
    problem: str
    prompt: str
    observations: list[str]
    turn_index: int
    config: HermesRuntimeConfig = field(default_factory=HermesRuntimeConfig)


@dataclass
class HermesAgentTurnResult:
    final_answer: str | None
    requested_verifications: list[HermesToolRequest]
    raw_output: str
    mode: str


@dataclass
class HermesBatchInput:
    proof_steps: list[str]
    config: HermesRuntimeConfig = field(default_factory=HermesRuntimeConfig)


@dataclass
class HermesVerificationResult:
    proof_step: str
    verdict: str
    feedback: str
    lean_artifact: str
    mode: str


@dataclass
class HermesAgentInput:
    problem: str
    config: HermesRuntimeConfig = field(default_factory=HermesRuntimeConfig)


@dataclass
class HermesAgentResult:
    problem: str
    answer: str
    raw_output: str
    mode: str


@dataclass
class HermesBatchResult:
    results: list[HermesVerificationResult]
