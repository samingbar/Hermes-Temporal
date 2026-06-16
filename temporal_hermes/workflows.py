from __future__ import annotations

from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy

from temporal_hermes.models import (
    HermesAgentInput,
    HermesAgentPromptInput,
    HermesAgentResult,
    HermesAgentTurnInput,
    HermesBatchInput,
    HermesBatchResult,
    HermesRuntimeConfig,
    HermesStepInput,
    HermesVerificationResult,
)

with workflow.unsafe.imports_passed_through():
    from temporal_hermes.activities import (
        prepare_agent_prompt,
        run_agent_reasoning_turn,
        verify_one_mathematical_step,
    )


def _retry_policy(max_attempts: int) -> RetryPolicy:
    return RetryPolicy(
        initial_interval=timedelta(seconds=5),
        backoff_coefficient=2.0,
        maximum_interval=timedelta(minutes=2),
        maximum_attempts=max(1, max_attempts),
        non_retryable_error_types=[
            "HermesConfigurationError",
            "FileNotFoundError",
            "ImportError",
            "ModuleNotFoundError",
            "ValueError",
        ],
    )


def _activity_retry_policy(config: HermesRuntimeConfig) -> RetryPolicy:
    attempts = config.max_attempts
    if not config.dry_run and not config.retry_live_side_effects:
        attempts = 1
    return _retry_policy(attempts)


@workflow.defn
class HermesStepWorkflow:
    @workflow.run
    async def run(self, input: HermesStepInput) -> HermesVerificationResult:
        return await workflow.execute_activity(
            verify_one_mathematical_step,
            input,
            start_to_close_timeout=timedelta(seconds=input.config.activity_timeout_seconds),
            retry_policy=_activity_retry_policy(input.config),
        )


@workflow.defn
class HermesAgentWorkflow:
    @workflow.run
    async def run(self, input: HermesAgentInput) -> HermesAgentResult:
        prepared = await workflow.execute_activity(
            prepare_agent_prompt,
            HermesAgentPromptInput(problem=input.problem, config=input.config),
            start_to_close_timeout=timedelta(seconds=input.config.activity_timeout_seconds),
            retry_policy=_activity_retry_policy(input.config),
            activity_id="agent-prepare-prompt",
        )
        observations: list[str] = []
        raw_turns: list[str] = []

        for turn_index in range(max(1, input.config.max_agent_turns)):
            turn = await workflow.execute_activity(
                run_agent_reasoning_turn,
                HermesAgentTurnInput(
                    problem=input.problem,
                    prompt=prepared.prompt,
                    observations=observations,
                    turn_index=turn_index,
                    config=input.config,
                ),
                start_to_close_timeout=timedelta(
                    seconds=input.config.activity_timeout_seconds
                ),
                retry_policy=_activity_retry_policy(input.config),
                activity_id=f"agent-turn-{turn_index}",
            )
            raw_turns.append(turn.raw_output)

            if turn.final_answer is not None:
                return HermesAgentResult(
                    problem=input.problem,
                    answer=turn.final_answer,
                    raw_output="\n\n".join(raw_turns),
                    mode=turn.mode,
                )

            if not turn.requested_verifications:
                return HermesAgentResult(
                    problem=input.problem,
                    answer="Agent turn completed without a final answer or verification request.",
                    raw_output="\n\n".join(raw_turns),
                    mode=turn.mode,
                )

            for request in turn.requested_verifications:
                verification = await workflow.execute_activity(
                    verify_one_mathematical_step,
                    HermesStepInput(proof_step=request.proof_step, config=input.config),
                    start_to_close_timeout=timedelta(
                        seconds=input.config.activity_timeout_seconds
                    ),
                    retry_policy=_activity_retry_policy(input.config),
                    activity_id=f"agent-{request.request_id}",
                )
                observations.append(
                    "\n".join(
                        [
                            f"Request: {request.request_id}",
                            f"Proof step: {request.proof_step}",
                            f"Verdict: {verification.verdict}",
                            f"Feedback: {verification.feedback}",
                        ]
                    )
                )

        return HermesAgentResult(
            problem=input.problem,
            answer=(
                "Agent stopped after reaching the configured max_agent_turns "
                f"limit ({max(1, input.config.max_agent_turns)})."
            ),
            raw_output="\n\n".join(raw_turns),
            mode=prepared.mode,
        )


@workflow.defn
class HermesBatchWorkflow:
    @workflow.run
    async def run(self, input: HermesBatchInput) -> HermesBatchResult:
        results: list[HermesVerificationResult] = []
        for proof_step in input.proof_steps:
            result = await workflow.execute_activity(
                verify_one_mathematical_step,
                HermesStepInput(proof_step=proof_step, config=input.config),
                start_to_close_timeout=timedelta(
                    seconds=input.config.activity_timeout_seconds
                ),
                retry_policy=_activity_retry_policy(input.config),
            )
            results.append(result)
        return HermesBatchResult(results=results)
