from __future__ import annotations

import os
import hashlib
import json
import re
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from temporalio import activity
from temporalio.exceptions import ApplicationError

from temporal_hermes.models import (
    HermesAgentInput,
    HermesAgentPromptInput,
    HermesAgentPromptResult,
    HermesAgentResult,
    HermesAgentTurnInput,
    HermesAgentTurnResult,
    HermesProblemInput,
    HermesRuntimeConfig,
    HermesStepInput,
    HermesToolRequest,
    HermesVerificationResult,
)


VERIFY_ACTIVITY = "hermes.verify_one_mathematical_step"
SOLVE_ACTIVITY = "hermes.solve_problem"
PREPARE_AGENT_PROMPT_ACTIVITY = "hermes.prepare_agent_prompt"
AGENT_REASONING_TURN_ACTIVITY = "hermes.agent_reasoning_turn"


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _cache_root() -> Path:
    return _project_root() / ".hermes_temporal_cache" / "activity_results"


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    return value


def _activity_cache_key(activity_name: str, input: Any) -> str:
    payload = json.dumps(
        {"activity": activity_name, "input": _jsonable(input)},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _cache_path(activity_name: str, input: Any) -> Path:
    return _cache_root() / activity_name.replace(".", "_") / f"{_activity_cache_key(activity_name, input)}.json"


def _read_cached_verification(path: Path) -> HermesVerificationResult | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return HermesVerificationResult(**data)


def _read_cached_agent_turn(path: Path) -> HermesAgentTurnResult | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    requests = [HermesToolRequest(**item) for item in data.get("requested_verifications", [])]
    return HermesAgentTurnResult(
        final_answer=data.get("final_answer"),
        requested_verifications=requests,
        raw_output=data["raw_output"],
        mode=data["mode"],
    )


def _write_cache(path: Path, result: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(".tmp")
    temp_path.write_text(
        json.dumps(_jsonable(result), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temp_path.replace(path)


def _resolve_project_path(path: str) -> str:
    candidate = Path(path)
    if candidate.is_absolute():
        return str(candidate)
    return str((_project_root() / candidate).resolve())


def _configure_process_environment() -> None:
    root = _project_root()
    os.chdir(root)
    os.environ.setdefault("HERMES_LEAN_WORKSPACE", str((root / "repl").resolve()))


def _verdict_from_feedback(feedback: str) -> str:
    if "**CORRECT**" in feedback:
        return "correct"
    if "**INCORRECT**" in feedback:
        return "incorrect"
    return "verification_failure"


def _dry_run_verify(proof_step: str) -> HermesVerificationResult:
    compact = " ".join(proof_step.lower().replace(" ", "").split())
    if "2+2=4" in compact:
        feedback = "**CORRECT**\nDry-run verifier accepted the arithmetic identity."
    elif "2+2=5" in compact:
        feedback = "**INCORRECT**\nDry-run verifier rejected the arithmetic identity."
    else:
        feedback = (
            "**VERIFICATION FAILURE**\n"
            "Dry-run mode only recognizes simple 2+2 smoke-test claims."
        )

    return HermesVerificationResult(
        proof_step=proof_step,
        verdict=_verdict_from_feedback(feedback),
        feedback=feedback,
        lean_artifact="/-\nDry-run mode did not invoke Lean.\n-/",
        mode="dry-run",
    )


def _build_scheduler(config: HermesRuntimeConfig):
    from prover.lean.verifier import Lean4ServerScheduler
    from prover.utils import load_config

    lean_config = load_config(_resolve_project_path(config.lean_server_config))
    return Lean4ServerScheduler(
        max_concurrent_requests=lean_config.get("lean_max_concurrent_requests", 4),
        timeout=lean_config.get("lean_timeout", 120),
        memory_limit=lean_config.get("lean_memory_limit", 10),
        name=lean_config.get("name", "temporal-hermes-lean"),
    )


def _build_embedding_model(config: HermesRuntimeConfig):
    if not config.use_memory:
        return None

    from langchain_huggingface.embeddings import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=config.embedding_model_name,
        encode_kwargs={"normalize_embeddings": True},
    )


def _ensure_live_prerequisites() -> None:
    lean_workspace = Path(os.environ["HERMES_LEAN_WORKSPACE"])
    if not (lean_workspace / "lakefile.lean").exists() and not (
        lean_workspace / "lakefile.toml"
    ).exists():
        raise ApplicationError(
            "Lean REPL workspace is missing. Run "
            "`git submodule update --init --recursive` and `cd repl && lake build`.",
            type="HermesConfigurationError",
            non_retryable=True,
        )


def _ensure_provider_credentials(config: HermesRuntimeConfig) -> None:
    if config.model_provider == "openai" and not os.getenv(config.openai_api_key_env):
        raise ApplicationError(
            f"{config.openai_api_key_env} is not set for OpenAI model calls.",
            type="HermesConfigurationError",
            non_retryable=True,
        )
    if config.model_provider == "deepseek" and not os.getenv(config.deepseek_api_key_env):
        raise ApplicationError(
            f"{config.deepseek_api_key_env} is not set for DeepSeek model calls.",
            type="HermesConfigurationError",
            non_retryable=True,
        )


def _application_error(exc: BaseException) -> ApplicationError:
    if isinstance(exc, ApplicationError):
        return exc
    if isinstance(exc, (FileNotFoundError, ImportError, ModuleNotFoundError, ValueError)):
        return ApplicationError(
            str(exc),
            type=exc.__class__.__name__,
            non_retryable=True,
        )
    return ApplicationError(str(exc), type=exc.__class__.__name__)


def _raise_activity_error(exc: BaseException) -> None:
    if isinstance(exc, ApplicationError):
        raise exc
    raise _application_error(exc) from exc


@activity.defn(name=VERIFY_ACTIVITY)
def verify_one_mathematical_step(input: HermesStepInput) -> HermesVerificationResult:
    activity.heartbeat("starting verification")
    if input.config.dry_run:
        return _dry_run_verify(input.proof_step)

    cache_path = _cache_path(VERIFY_ACTIVITY, input)
    cached_result = _read_cached_verification(cache_path)
    if cached_result is not None:
        activity.heartbeat("returning cached verification")
        return cached_result

    try:
        _configure_process_environment()
        _ensure_live_prerequisites()
        _ensure_provider_credentials(input.config)

        from hermes import HermesReasoner

        scheduler = _build_scheduler(input.config)
        try:
            activity.heartbeat("running HERMES verifier")
            reasoner = HermesReasoner(
                scheduler=scheduler,
                translator_config=_resolve_project_path(input.config.translator_config),
                prover_config=_resolve_project_path(input.config.prover_config),
                embedding_model=_build_embedding_model(input.config),
                auxiliary_llm_config=None,
                user_id=input.config.user_id,
            )
            feedback, lean_artifact = reasoner._run(input.proof_step)
            result = HermesVerificationResult(
                proof_step=input.proof_step,
                verdict=_verdict_from_feedback(feedback),
                feedback=feedback,
                lean_artifact=lean_artifact,
                mode="live",
            )
            _write_cache(cache_path, result)
            return result
        finally:
            scheduler.close()
    except Exception as exc:
        _raise_activity_error(exc)


def _build_auxiliary_llm_config(config: HermesRuntimeConfig):
    if config.model_provider == "openai":
        return {
            "model_path": config.auxiliary_model_name,
            "api_key": os.getenv(config.openai_api_key_env),
            "base_url": config.openai_base_url,
            "api_mode": True,
            "model_args": {
                "temperature": 0.3,
                "max_tokens": 8192,
                "max_completion_tokens": 8192,
                "top_p": 0.95,
                "timeout": 300,
                "reasoning_effort": config.reasoning_effort,
            },
        }

    if config.model_provider != "deepseek":
        raise ValueError(f"Unsupported model provider: {config.model_provider!r}")

    return {
        "model_path": config.auxiliary_model_name,
        "api_key": os.getenv(config.deepseek_api_key_env),
        "base_url": config.deepseek_base_url,
        "api_mode": True,
        "model_args": {
            "temperature": 0.95,
            "max_tokens": 8192,
            "top_p": 0.95,
            "timeout": 300,
        },
    }


def _build_reasoning_llm(config: HermesRuntimeConfig):
    if config.model_provider == "openai":
        from langchain_openai import ChatOpenAI

        kwargs: dict[str, Any] = {
            "model": config.reasoning_model_name,
            "temperature": 0.3,
            "max_completion_tokens": 8192,
            "timeout": 300,
            "max_retries": 0,
            "base_url": config.openai_base_url,
        }
        api_key = os.getenv(config.openai_api_key_env)
        if api_key:
            kwargs["api_key"] = api_key
        if config.reasoning_effort:
            kwargs["reasoning_effort"] = config.reasoning_effort
        return ChatOpenAI(**kwargs)

    if config.model_provider == "deepseek":
        from langchain_deepseek import ChatDeepSeek

        return ChatDeepSeek(
            model=config.reasoning_model_name,
            temperature=0.95,
            max_tokens=8192,
            timeout=300,
            max_retries=0,
        )

    raise ValueError(f"Unsupported model provider: {config.model_provider!r}")


def _stringify_agent_output(output: Any) -> str:
    messages = output.get("messages") if isinstance(output, dict) else None
    if not messages:
        return str(output)
    final_message = messages[-1]
    content = getattr(final_message, "content", None)
    return content if content is not None else str(final_message)


def _agent_system_prompt() -> str:
    return (
        "You are a mathematical reasoning agent running inside a Temporal workflow. "
        "You may request formal verification for exactly one critical proof step per turn. "
        "Respond with strict JSON only. To request verification, return "
        '{"action":"verify","proof_step":"the step to verify with all needed context"}. '
        "To finish, return "
        '{"action":"final","answer":"the final concise answer"}.'
    )


def _extract_json_object(text: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        try:
            parsed = json.loads(fenced.group(1))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _content_from_llm_message(message: Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for item in content:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                chunks.append(item["text"])
        return "\n".join(chunks)
    return str(content)


def _agent_messages(input: HermesAgentTurnInput) -> list[dict[str, str]]:
    context = input.prompt
    if input.observations:
        context = (
            f"{context}\n\nPrevious Temporal verification results:\n"
            + "\n\n".join(input.observations)
        )
    return [
        {"role": "system", "content": _agent_system_prompt()},
        {
            "role": "user",
            "content": (
                f"{context}\n\nThis is turn {input.turn_index + 1}. "
                "Return only the JSON object for your next action."
            ),
        },
    ]


def _turn_from_text(text: str, input: HermesAgentTurnInput) -> HermesAgentTurnResult:
    parsed = _extract_json_object(text)
    if not parsed:
        return HermesAgentTurnResult(
            final_answer=text,
            requested_verifications=[],
            raw_output=text,
            mode="live",
        )

    action = str(parsed.get("action") or "").lower()
    if action == "verify":
        proof_step = str(parsed.get("proof_step") or "").strip()
        if proof_step:
            request = HermesToolRequest(
                request_id=f"turn-{input.turn_index}-verify-0",
                proof_step=proof_step,
            )
            return HermesAgentTurnResult(
                final_answer=None,
                requested_verifications=[request],
                raw_output=text,
                mode="live",
            )

    answer = str(parsed.get("answer") or text)
    return HermesAgentTurnResult(
        final_answer=answer,
        requested_verifications=[],
        raw_output=text,
        mode="live",
    )


@activity.defn(name=PREPARE_AGENT_PROMPT_ACTIVITY)
def prepare_agent_prompt(input: HermesAgentPromptInput) -> HermesAgentPromptResult:
    activity.heartbeat("preparing prompt")
    if input.config.dry_run:
        prompt = (
            "Dry-run Temporal HERMES agent received the problem and skipped "
            "LLM/Lean execution."
        )
        return HermesAgentPromptResult(problem=input.problem, prompt=prompt, mode="dry-run")

    try:
        _configure_process_environment()
        _ensure_provider_credentials(input.config)
        prompt_schema = (_project_root() / "prompts" / "zero_shot_cot.txt").read_text(
            encoding="utf-8"
        )
        return HermesAgentPromptResult(
            problem=input.problem,
            prompt=prompt_schema.replace("<question>", input.problem),
            mode="live",
        )
    except Exception as exc:
        _raise_activity_error(exc)


@activity.defn(name=AGENT_REASONING_TURN_ACTIVITY)
def run_agent_reasoning_turn(input: HermesAgentTurnInput) -> HermesAgentTurnResult:
    activity.heartbeat(f"running agent turn {input.turn_index + 1}")
    if input.config.dry_run:
        answer = (
            "Dry-run Temporal HERMES agent received the problem and skipped "
            "LLM/Lean execution."
        )
        return HermesAgentTurnResult(
            final_answer=answer,
            requested_verifications=[],
            raw_output=answer,
            mode="dry-run",
        )

    cache_path = _cache_path(AGENT_REASONING_TURN_ACTIVITY, input)
    cached_result = _read_cached_agent_turn(cache_path)
    if cached_result is not None:
        activity.heartbeat("returning cached agent turn")
        return cached_result

    try:
        _configure_process_environment()
        _ensure_provider_credentials(input.config)
        llm = _build_reasoning_llm(input.config)
        message = llm.invoke(_agent_messages(input))
        text = _content_from_llm_message(message)
        result = _turn_from_text(text, input)
        _write_cache(cache_path, result)
        return result
    except Exception as exc:
        _raise_activity_error(exc)


@activity.defn(name=SOLVE_ACTIVITY)
def solve_problem(input: HermesProblemInput | HermesAgentInput) -> HermesAgentResult:
    activity.heartbeat("starting agent")
    if input.config.dry_run:
        answer = (
            "Dry-run Temporal HERMES agent received the problem and skipped "
            "LLM/Lean execution."
        )
        return HermesAgentResult(
            problem=input.problem,
            answer=answer,
            raw_output=answer,
            mode="dry-run",
        )

    try:
        _configure_process_environment()
        _ensure_live_prerequisites()
        _ensure_provider_credentials(input.config)

        from langgraph.prebuilt import create_react_agent

        from hermes import HermesReasoner

        prompt_schema = (_project_root() / "prompts" / "zero_shot_cot.txt").read_text(
            encoding="utf-8"
        )
        scheduler = _build_scheduler(input.config)
        try:
            reasoner = HermesReasoner(
                scheduler=scheduler,
                translator_config=_resolve_project_path(input.config.translator_config),
                prover_config=_resolve_project_path(input.config.prover_config),
                embedding_model=_build_embedding_model(input.config),
                auxiliary_llm_config=_build_auxiliary_llm_config(input.config),
                user_id=input.config.user_id,
            )
            llm = _build_reasoning_llm(input.config)
            agent = create_react_agent(
                model=llm,
                tools=[reasoner],
                prompt=(
                    "You are a helpful assistant who is proficient in mathematics "
                    "and uses verification tools to make sure every step is correct."
                ),
            )
            output = agent.invoke(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": prompt_schema.replace("<question>", input.problem),
                        }
                    ]
                },
                {"recursion_limit": input.config.max_recursion_limit},
            )
            return HermesAgentResult(
                problem=input.problem,
                answer=_stringify_agent_output(output),
                raw_output=str(output),
                mode="live",
            )
        finally:
            scheduler.close()
    except Exception as exc:
        _raise_activity_error(exc)
