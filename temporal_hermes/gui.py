from __future__ import annotations

import argparse
import asyncio
import json
import mimetypes
import os
import socket
import threading
from dataclasses import asdict
from datetime import timedelta
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from uuid import uuid4

from temporalio.client import Client
from temporalio.worker import Worker

from temporal_hermes.activities import (
    prepare_agent_prompt,
    run_agent_reasoning_turn,
    solve_problem,
    verify_one_mathematical_step,
)
from temporal_hermes.models import (
    HermesAgentInput,
    HermesBatchInput,
    HermesRuntimeConfig,
    HermesStepInput,
)
from temporal_hermes.start_workflow import PROVIDER_DEFAULTS
from temporal_hermes.worker import DEFAULT_TASK_QUEUE, DEFAULT_TEMPORAL_ADDRESS
from temporal_hermes.workflows import HermesAgentWorkflow, HermesBatchWorkflow, HermesStepWorkflow


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STATIC_ROOT = Path(__file__).resolve().parent / "gui_static"


def _provider_defaults(provider: str) -> dict[str, str]:
    if provider not in PROVIDER_DEFAULTS:
        raise ValueError(f"Unsupported model provider: {provider!r}")
    return PROVIDER_DEFAULTS[provider]


def _runtime_config(payload: dict[str, Any]) -> HermesRuntimeConfig:
    provider = str(payload.get("modelProvider") or "openai")
    defaults = _provider_defaults(provider)
    return HermesRuntimeConfig(
        translator_config=payload.get("translatorConfig") or defaults["translator_config"],
        prover_config=payload.get("proverConfig") or defaults["prover_config"],
        lean_server_config=payload.get("leanServerConfig") or "configs/lean4_server.py",
        model_provider=provider,
        reasoning_model_name=payload.get("reasoningModel") or defaults["reasoning_model"],
        auxiliary_model_name=payload.get("auxiliaryModel") or defaults["auxiliary_model"],
        openai_base_url=payload.get("openaiBaseUrl")
        or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        openai_api_key_env=payload.get("openaiApiKeyEnv") or "OPENAI_API_KEY",
        deepseek_base_url=payload.get("deepseekBaseUrl") or "https://api.deepseek.com",
        deepseek_api_key_env=payload.get("deepseekApiKeyEnv") or "DEEPSEEK_API_KEY",
        reasoning_effort=payload.get("reasoningEffort") or "medium",
        embedding_model_name=payload.get("embeddingModel") or "Qwen/Qwen3-Embedding-0.6B",
        use_memory=bool(payload.get("useMemory")),
        dry_run=bool(payload.get("dryRun", True)),
        workflow_timeout_seconds=int(payload.get("workflowTimeoutSeconds") or 1800),
        activity_timeout_seconds=int(payload.get("activityTimeoutSeconds") or 1500),
        max_attempts=int(payload.get("maxAttempts") or 2),
        retry_live_side_effects=bool(payload.get("retryLiveSideEffects")),
        max_recursion_limit=int(payload.get("maxRecursionLimit") or 100),
        max_agent_turns=int(payload.get("maxAgentTurns") or 12),
    )


def _split_temporal_address(address: str) -> tuple[str, int]:
    if ":" not in address:
        return address, 7233
    host, port = address.rsplit(":", 1)
    return host, int(port)


def _is_port_open(address: str, timeout: float = 0.4) -> bool:
    try:
        with socket.create_connection(_split_temporal_address(address), timeout=timeout):
            return True
    except OSError:
        return False


def _lean_ready() -> bool:
    workspace = Path(os.getenv("HERMES_LEAN_WORKSPACE", PROJECT_ROOT / "repl"))
    return (workspace / "lakefile.lean").exists() or (workspace / "lakefile.toml").exists()


def _api_key_ready(provider: str, payload: dict[str, Any]) -> bool:
    if provider == "openai":
        return bool(os.getenv(payload.get("openaiApiKeyEnv") or "OPENAI_API_KEY"))
    if provider == "deepseek":
        return bool(os.getenv(payload.get("deepseekApiKeyEnv") or "DEEPSEEK_API_KEY"))
    return False


async def _execute_workflow(payload: dict[str, Any]) -> dict[str, Any]:
    temporal_address = payload.get("temporalAddress") or DEFAULT_TEMPORAL_ADDRESS
    namespace = payload.get("namespace") or "default"
    task_queue = payload.get("taskQueue") or DEFAULT_TASK_QUEUE
    workflow_type = payload.get("workflowType") or "verify-step"
    prompt = str(payload.get("prompt") or "").strip()

    if not prompt:
        raise ValueError("Problem or proof step is required.")

    config = _runtime_config(payload)
    client = await Client.connect(temporal_address, namespace=namespace)
    execution_timeout = timedelta(seconds=config.workflow_timeout_seconds)

    if workflow_type == "verify-step":
        result = await client.execute_workflow(
            HermesStepWorkflow.run,
            HermesStepInput(proof_step=prompt, config=config),
            id=f"gui-hermes-step-{uuid4()}",
            task_queue=task_queue,
            execution_timeout=execution_timeout,
        )
    elif workflow_type == "solve-problem":
        result = await client.execute_workflow(
            HermesAgentWorkflow.run,
            HermesAgentInput(problem=prompt, config=config),
            id=f"gui-hermes-agent-{uuid4()}",
            task_queue=task_queue,
            execution_timeout=execution_timeout,
        )
    elif workflow_type == "batch-verify":
        proof_steps = [line.strip() for line in prompt.splitlines() if line.strip()]
        result = await client.execute_workflow(
            HermesBatchWorkflow.run,
            HermesBatchInput(proof_steps=proof_steps, config=config),
            id=f"gui-hermes-batch-{uuid4()}",
            task_queue=task_queue,
            execution_timeout=execution_timeout,
        )
    else:
        raise ValueError(f"Unsupported workflow type: {workflow_type!r}")

    return asdict(result)


class EmbeddedWorker:
    def __init__(self, temporal_address: str, namespace: str, task_queue: str) -> None:
        self.temporal_address = temporal_address
        self.namespace = namespace
        self.task_queue = task_queue
        self.ready = False
        self.error: str | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="hermes-gui-worker", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            asyncio.run(self._run_async())
        except Exception as exc:
            self.error = str(exc)
            self.ready = False

    async def _run_async(self) -> None:
        import concurrent.futures

        client = await Client.connect(self.temporal_address, namespace=self.namespace)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as activity_executor:
            worker = Worker(
                client,
                task_queue=self.task_queue,
                workflows=[HermesStepWorkflow, HermesAgentWorkflow, HermesBatchWorkflow],
                activities=[
                    verify_one_mathematical_step,
                    prepare_agent_prompt,
                    run_agent_reasoning_turn,
                    solve_problem,
                ],
                activity_executor=activity_executor,
            )
            self.ready = True
            await worker.run()


class GuiState:
    def __init__(self, args: argparse.Namespace) -> None:
        self.temporal_address = args.temporal_address
        self.namespace = args.namespace
        self.task_queue = args.task_queue
        self.embedded_worker: EmbeddedWorker | None = None
        if args.embedded_worker:
            self.embedded_worker = EmbeddedWorker(
                temporal_address=args.temporal_address,
                namespace=args.namespace,
                task_queue=args.task_queue,
            )
            self.embedded_worker.start()


class HermesGuiHandler(BaseHTTPRequestHandler):
    state: GuiState

    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_GET(self) -> None:
        if self.path == "/api/status":
            self._send_json(self._status_payload())
            return
        if self.path.startswith("/assets/"):
            self._serve_file(PROJECT_ROOT / self.path.lstrip("/"))
            return
        if self.path in {"/", "/index.html"}:
            self._serve_file(STATIC_ROOT / "index.html")
            return
        if self.path.startswith("/static/"):
            self._serve_file(STATIC_ROOT / self.path.removeprefix("/static/"))
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if self.path != "/api/run":
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        try:
            payload = self._read_json()
            result = asyncio.run(_execute_workflow(payload))
            self._send_json({"ok": True, "result": result})
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw or "{}")

    def _status_payload(self) -> dict[str, Any]:
        worker = self.state.embedded_worker
        worker_status = "external"
        worker_error = None
        if worker is not None:
            worker_status = "ready" if worker.ready else "starting"
            worker_error = worker.error
            if worker_error:
                worker_status = "error"

        return {
            "temporalAddress": self.state.temporal_address,
            "namespace": self.state.namespace,
            "taskQueue": self.state.task_queue,
            "temporalConnected": _is_port_open(self.state.temporal_address),
            "embeddedWorker": worker_status,
            "embeddedWorkerError": worker_error,
            "leanReady": _lean_ready(),
            "openaiKeyReady": _api_key_ready("openai", {}),
            "deepseekKeyReady": _api_key_ready("deepseek", {}),
        }

    def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_file(self, path: Path) -> None:
        if not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        body = path.read_bytes()
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Temporal HERMES web GUI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--temporal-address", default=os.getenv("TEMPORAL_ADDRESS", DEFAULT_TEMPORAL_ADDRESS))
    parser.add_argument("--namespace", default=os.getenv("TEMPORAL_NAMESPACE", "default"))
    parser.add_argument("--task-queue", default=os.getenv("HERMES_TASK_QUEUE", DEFAULT_TASK_QUEUE))
    parser.add_argument(
        "--no-embedded-worker",
        action="store_false",
        dest="embedded_worker",
        help="Do not start a HERMES worker inside the GUI process.",
    )
    parser.set_defaults(embedded_worker=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    handler = type("ConfiguredHermesGuiHandler", (HermesGuiHandler,), {})
    handler.state = GuiState(args)

    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"Temporal HERMES GUI running at http://{args.host}:{args.port}")
    print(
        f"Temporal target {args.temporal_address} namespace {args.namespace!r} "
        f"task queue {args.task_queue!r}"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
