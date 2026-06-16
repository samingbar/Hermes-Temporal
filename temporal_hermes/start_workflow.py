from __future__ import annotations

import argparse
import asyncio
import os
from dataclasses import asdict
from datetime import timedelta
from uuid import uuid4

from temporalio.client import Client

from temporal_hermes.models import (
    HermesAgentInput,
    HermesBatchInput,
    HermesRuntimeConfig,
    HermesStepInput,
)
from temporal_hermes.worker import DEFAULT_TASK_QUEUE, DEFAULT_TEMPORAL_ADDRESS
from temporal_hermes.workflows import HermesAgentWorkflow, HermesBatchWorkflow, HermesStepWorkflow


PROVIDER_DEFAULTS = {
    "openai": {
        "translator_config": "configs/translators/openai.py",
        "prover_config": "configs/provers/openai.py",
        "reasoning_model": "gpt-5.4-mini",
        "auxiliary_model": "gpt-5.4-mini",
    },
    "deepseek": {
        "translator_config": "configs/translators/deepseek_v4_flash.py",
        "prover_config": "configs/provers/deepseek_v4_flash.py",
        "reasoning_model": "deepseek-chat",
        "auxiliary_model": "deepseek-chat",
    },
}


def _runtime_config(args: argparse.Namespace) -> HermesRuntimeConfig:
    defaults = PROVIDER_DEFAULTS[args.model_provider]
    return HermesRuntimeConfig(
        translator_config=args.translator_config or defaults["translator_config"],
        prover_config=args.prover_config or defaults["prover_config"],
        lean_server_config=args.lean_server_config,
        model_provider=args.model_provider,
        reasoning_model_name=args.reasoning_model or defaults["reasoning_model"],
        auxiliary_model_name=args.auxiliary_model or defaults["auxiliary_model"],
        openai_base_url=args.openai_base_url,
        openai_api_key_env=args.openai_api_key_env,
        deepseek_base_url=args.deepseek_base_url,
        deepseek_api_key_env=args.deepseek_api_key_env,
        reasoning_effort=args.reasoning_effort,
        embedding_model_name=args.embedding_model,
        use_memory=args.use_memory,
        dry_run=args.dry_run,
        workflow_timeout_seconds=args.workflow_timeout_seconds,
        activity_timeout_seconds=args.activity_timeout_seconds,
        max_attempts=args.max_attempts,
        retry_live_side_effects=args.retry_live_side_effects,
        max_agent_turns=args.max_agent_turns,
    )


def _add_common_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--task-queue", default=os.getenv("HERMES_TASK_QUEUE", DEFAULT_TASK_QUEUE))
    parser.add_argument("--temporal-address", default=os.getenv("TEMPORAL_ADDRESS", DEFAULT_TEMPORAL_ADDRESS))
    parser.add_argument("--namespace", default=os.getenv("TEMPORAL_NAMESPACE", "default"))
    parser.add_argument("--model-provider", choices=sorted(PROVIDER_DEFAULTS), default="openai")
    parser.add_argument("--translator-config")
    parser.add_argument("--prover-config")
    parser.add_argument("--lean-server-config", default="configs/lean4_server.py")
    parser.add_argument("--reasoning-model")
    parser.add_argument("--auxiliary-model")
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--openai-base-url", default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--openai-api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--deepseek-base-url", default="https://api.deepseek.com")
    parser.add_argument("--deepseek-api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--embedding-model", default="Qwen/Qwen3-Embedding-0.6B")
    parser.add_argument("--workflow-timeout-seconds", type=int, default=1800)
    parser.add_argument("--activity-timeout-seconds", type=int, default=1500)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--max-agent-turns", type=int, default=12)
    parser.add_argument(
        "--retry-live-side-effects",
        action="store_true",
        help=(
            "Allow live OpenAI/Lean activities to retry. By default live activities "
            "run once to avoid duplicating side effects and model spend."
        ),
    )
    parser.add_argument("--use-memory", action="store_true")
    parser.add_argument("--dry-run", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Start Temporal HERMES workflows.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    verify = subparsers.add_parser("verify-step", help="Verify one mathematical proof step.")
    _add_common_options(verify)
    verify.add_argument("proof_step")

    solve = subparsers.add_parser("solve-problem", help="Run the HERMES agent on one problem.")
    _add_common_options(solve)
    solve.add_argument("problem")

    batch = subparsers.add_parser("batch-verify", help="Verify proof steps from a text file.")
    _add_common_options(batch)
    batch.add_argument("steps_file", help="One proof step per non-empty line.")

    return parser


async def main() -> None:
    args = build_parser().parse_args()
    client = await Client.connect(args.temporal_address, namespace=args.namespace)
    config = _runtime_config(args)

    if args.command == "verify-step":
        result = await client.execute_workflow(
            HermesStepWorkflow.run,
            HermesStepInput(proof_step=args.proof_step, config=config),
            id=f"hermes-step-{uuid4()}",
            task_queue=args.task_queue,
            execution_timeout=timedelta(seconds=config.workflow_timeout_seconds),
        )
    elif args.command == "solve-problem":
        result = await client.execute_workflow(
            HermesAgentWorkflow.run,
            HermesAgentInput(problem=args.problem, config=config),
            id=f"hermes-agent-{uuid4()}",
            task_queue=args.task_queue,
            execution_timeout=timedelta(seconds=config.workflow_timeout_seconds),
        )
    else:
        with open(args.steps_file, "r", encoding="utf-8") as file:
            proof_steps = [line.strip() for line in file if line.strip()]
        result = await client.execute_workflow(
            HermesBatchWorkflow.run,
            HermesBatchInput(proof_steps=proof_steps, config=config),
            id=f"hermes-batch-{uuid4()}",
            task_queue=args.task_queue,
            execution_timeout=timedelta(seconds=config.workflow_timeout_seconds),
        )

    print(asdict(result))


if __name__ == "__main__":
    asyncio.run(main())
