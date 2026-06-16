from __future__ import annotations

import asyncio
import concurrent.futures
import os

from temporalio.client import Client
from temporalio.worker import Worker

from temporal_hermes.activities import (
    prepare_agent_prompt,
    run_agent_reasoning_turn,
    solve_problem,
    verify_one_mathematical_step,
)
from temporal_hermes.workflows import HermesAgentWorkflow, HermesBatchWorkflow, HermesStepWorkflow


DEFAULT_TEMPORAL_ADDRESS = "localhost:7233"
DEFAULT_TASK_QUEUE = "hermes-agent-task-queue"


async def main() -> None:
    temporal_address = os.getenv("TEMPORAL_ADDRESS", DEFAULT_TEMPORAL_ADDRESS)
    namespace = os.getenv("TEMPORAL_NAMESPACE", "default")
    task_queue = os.getenv("HERMES_TASK_QUEUE", DEFAULT_TASK_QUEUE)

    client = await Client.connect(temporal_address, namespace=namespace)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as activity_executor:
        worker = Worker(
            client,
            task_queue=task_queue,
            workflows=[HermesStepWorkflow, HermesAgentWorkflow, HermesBatchWorkflow],
            activities=[
                verify_one_mathematical_step,
                prepare_agent_prompt,
                run_agent_reasoning_turn,
                solve_problem,
            ],
            activity_executor=activity_executor,
        )
        print(
            f"Temporal HERMES worker polling task queue {task_queue!r} "
            f"on {temporal_address} namespace {namespace!r}"
        )
        await worker.run()


if __name__ == "__main__":
    asyncio.run(main())
