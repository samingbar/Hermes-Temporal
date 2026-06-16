from __future__ import annotations

import concurrent.futures
import asyncio
import shutil
from uuid import uuid4

import pytest
from temporalio import activity
from temporalio.exceptions import ApplicationError
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker

from temporal_hermes.activities import (
    AGENT_REASONING_TURN_ACTIVITY,
    PREPARE_AGENT_PROMPT_ACTIVITY,
    VERIFY_ACTIVITY,
    _activity_cache_key,
    _raise_activity_error,
    prepare_agent_prompt,
    run_agent_reasoning_turn,
    verify_one_mathematical_step,
)
from temporal_hermes.models import (
    HermesAgentInput,
    HermesAgentPromptInput,
    HermesAgentPromptResult,
    HermesAgentTurnInput,
    HermesAgentTurnResult,
    HermesBatchInput,
    HermesRuntimeConfig,
    HermesStepInput,
    HermesToolRequest,
    HermesVerificationResult,
)
from temporal_hermes.workflows import (
    _activity_retry_policy,
    HermesAgentWorkflow,
    HermesBatchWorkflow,
    HermesStepWorkflow,
)


def _temporal_cli_path() -> str:
    temporal = shutil.which("temporal")
    assert temporal is not None, "Temporal CLI must be installed for local workflow tests"
    return temporal


@activity.defn(name=PREPARE_AGENT_PROMPT_ACTIVITY)
def fake_prepare_agent_prompt(input: HermesAgentPromptInput) -> HermesAgentPromptResult:
    return HermesAgentPromptResult(
        problem=input.problem,
        prompt=f"Prepared: {input.problem}",
        mode="test",
    )


@activity.defn(name=AGENT_REASONING_TURN_ACTIVITY)
def fake_agent_reasoning_turn(input: HermesAgentTurnInput) -> HermesAgentTurnResult:
    if input.turn_index == 0:
        return HermesAgentTurnResult(
            final_answer=None,
            requested_verifications=[
                HermesToolRequest(
                    request_id="turn-0-verify-0",
                    proof_step="Prove that 2 + 2 = 4.",
                )
            ],
            raw_output='{"action":"verify","proof_step":"Prove that 2 + 2 = 4."}',
            mode="test",
        )
    return HermesAgentTurnResult(
        final_answer=f"Observed {len(input.observations)} verification result.",
        requested_verifications=[],
        raw_output='{"action":"final","answer":"done"}',
        mode="test",
    )


@activity.defn(name=VERIFY_ACTIVITY)
def fake_verify_one_mathematical_step(input: HermesStepInput) -> HermesVerificationResult:
    return HermesVerificationResult(
        proof_step=input.proof_step,
        verdict="correct",
        feedback="**CORRECT**\nMock verifier accepted the step.",
        lean_artifact="/- mock -/",
        mode="test",
    )


def test_activity_error_reraise_does_not_self_chain_application_error():
    error = ApplicationError(
        "Lean REPL workspace is missing.",
        type="HermesConfigurationError",
        non_retryable=True,
    )

    with pytest.raises(ApplicationError) as captured:
        _raise_activity_error(error)

    assert captured.value is error
    assert captured.value.__cause__ is None


def test_live_retry_policy_is_single_attempt_by_default():
    config = HermesRuntimeConfig(dry_run=False, max_attempts=5)

    assert _activity_retry_policy(config).maximum_attempts == 1


def test_live_retry_policy_can_be_explicitly_enabled():
    config = HermesRuntimeConfig(
        dry_run=False,
        max_attempts=5,
        retry_live_side_effects=True,
    )

    assert _activity_retry_policy(config).maximum_attempts == 5


def test_dry_run_retry_policy_keeps_requested_attempts():
    config = HermesRuntimeConfig(dry_run=True, max_attempts=5)

    assert _activity_retry_policy(config).maximum_attempts == 5


def test_activity_cache_key_is_deterministic_and_input_sensitive():
    config = HermesRuntimeConfig(dry_run=False)
    first = HermesStepInput(proof_step="Prove that 2 + 2 = 4.", config=config)
    same = HermesStepInput(proof_step="Prove that 2 + 2 = 4.", config=config)
    different = HermesStepInput(proof_step="Prove that 2 + 2 = 5.", config=config)

    assert _activity_cache_key(VERIFY_ACTIVITY, first) == _activity_cache_key(
        VERIFY_ACTIVITY, same
    )
    assert _activity_cache_key(VERIFY_ACTIVITY, first) != _activity_cache_key(
        VERIFY_ACTIVITY, different
    )


def test_step_workflow_dry_run_verifies_known_identity():
    asyncio.run(_test_step_workflow_dry_run_verifies_known_identity())


async def _test_step_workflow_dry_run_verifies_known_identity():
    task_queue = f"test-hermes-step-{uuid4()}"
    async with await WorkflowEnvironment.start_local(
        dev_server_existing_path=_temporal_cli_path()
    ) as env:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            async with Worker(
                env.client,
                task_queue=task_queue,
                workflows=[HermesStepWorkflow],
                activities=[verify_one_mathematical_step],
                activity_executor=executor,
            ):
                result = await env.client.execute_workflow(
                    HermesStepWorkflow.run,
                    HermesStepInput(
                        proof_step="Prove that 2 + 2 = 4.",
                        config=HermesRuntimeConfig(dry_run=True),
                    ),
                    id=f"test-hermes-step-{uuid4()}",
                    task_queue=task_queue,
                )

    assert result.verdict == "correct"
    assert result.mode == "dry-run"


def test_agent_workflow_dry_run_returns_temporal_result():
    asyncio.run(_test_agent_workflow_dry_run_returns_temporal_result())


async def _test_agent_workflow_dry_run_returns_temporal_result():
    task_queue = f"test-hermes-agent-{uuid4()}"
    async with await WorkflowEnvironment.start_local(
        dev_server_existing_path=_temporal_cli_path()
    ) as env:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            async with Worker(
                env.client,
                task_queue=task_queue,
                workflows=[HermesAgentWorkflow],
                activities=[prepare_agent_prompt, run_agent_reasoning_turn],
                activity_executor=executor,
            ):
                result = await env.client.execute_workflow(
                    HermesAgentWorkflow.run,
                    HermesAgentInput(
                        problem="Prove that the sum of the first n odd integers is n^2.",
                        config=HermesRuntimeConfig(dry_run=True),
                    ),
                    id=f"test-hermes-agent-{uuid4()}",
                    task_queue=task_queue,
                )

    assert result.mode == "dry-run"
    assert "skipped LLM/Lean execution" in result.answer


def test_agent_workflow_runs_verification_as_separate_activity():
    asyncio.run(_test_agent_workflow_runs_verification_as_separate_activity())


async def _test_agent_workflow_runs_verification_as_separate_activity():
    task_queue = f"test-hermes-agent-loop-{uuid4()}"
    async with await WorkflowEnvironment.start_local(
        dev_server_existing_path=_temporal_cli_path()
    ) as env:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            async with Worker(
                env.client,
                task_queue=task_queue,
                workflows=[HermesAgentWorkflow],
                activities=[
                    fake_prepare_agent_prompt,
                    fake_agent_reasoning_turn,
                    fake_verify_one_mathematical_step,
                ],
                activity_executor=executor,
            ):
                result = await env.client.execute_workflow(
                    HermesAgentWorkflow.run,
                    HermesAgentInput(
                        problem="Use a mock verifier.",
                        config=HermesRuntimeConfig(dry_run=False, max_agent_turns=3),
                    ),
                    id=f"test-hermes-agent-loop-{uuid4()}",
                    task_queue=task_queue,
                )

    assert result.mode == "test"
    assert result.answer == "Observed 1 verification result."
    assert '"action":"verify"' in result.raw_output
    assert '"action":"final"' in result.raw_output


def test_batch_workflow_dry_run_preserves_order():
    asyncio.run(_test_batch_workflow_dry_run_preserves_order())


async def _test_batch_workflow_dry_run_preserves_order():
    task_queue = f"test-hermes-batch-{uuid4()}"
    async with await WorkflowEnvironment.start_local(
        dev_server_existing_path=_temporal_cli_path()
    ) as env:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            async with Worker(
                env.client,
                task_queue=task_queue,
                workflows=[HermesBatchWorkflow],
                activities=[verify_one_mathematical_step],
                activity_executor=executor,
            ):
                result = await env.client.execute_workflow(
                    HermesBatchWorkflow.run,
                    HermesBatchInput(
                        proof_steps=[
                            "Prove that 2 + 2 = 4.",
                            "Prove that 2 + 2 = 5.",
                        ],
                        config=HermesRuntimeConfig(dry_run=True),
                    ),
                    id=f"test-hermes-batch-{uuid4()}",
                    task_queue=task_queue,
                )

    assert [item.verdict for item in result.results] == ["correct", "incorrect"]
