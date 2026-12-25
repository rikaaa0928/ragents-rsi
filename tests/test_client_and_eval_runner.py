from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from ragents_rsi.client import RagentsApiClient
from ragents_rsi.eval_runner import run_eval_suite
from ragents_rsi.models import (
    EvalSplit,
    EvalSuite,
    EvalTask,
    HarnessBundle,
    LocalDevExtensionSpec,
    ModelRequestSpec,
    NodeExtensionOverrideSpec,
    NodeInterceptorOverrideSpec,
    SchedulingSpec,
    SessionExtensionOverride,
    VerifierSpec,
)
from ragents_rsi.trace_store import TraceStore


def _build_mock_apiserver():
    state = {"cancelled": [], "closed": [], "created": [], "patched_nodes": [], "patched_cluster": []}

    async def get_cluster(_request: Request) -> JSONResponse:
        return JSONResponse({"metadata": {"id": "cluster"}, "spec": {}, "mut_spec": {}, "status": {}})

    async def patch_cluster(request: Request) -> JSONResponse:
        body = await request.json()
        state["patched_cluster"].append(body)
        return JSONResponse({"metadata": {"id": "cluster"}, "spec": {}, "mut_spec": body.get("mut_spec", {}), "status": {}})

    async def list_nodes(_request: Request) -> JSONResponse:
        return JSONResponse([
            {
                "metadata": {"id": "node-exp-1"},
                "status": {
                    "phase": "ready",
                    "effective_labels": {"ragents.io/parallel-profile": "exp-1"},
                },
            }
        ])

    async def patch_node(request: Request) -> JSONResponse:
        nid = request.path_params["node_id"]
        body = await request.json()
        state["patched_nodes"].append((nid, body))
        return JSONResponse({"metadata": {"id": nid}, "status": {"phase": "ready"}})

    async def create_session(request: Request) -> JSONResponse:
        body = await request.json()
        sid = body.get("session_id") or f"sess_{len(state['created'])}"
        state["created"].append(body)
        return JSONResponse(
            {
                "session": {
                    "metadata": {"id": sid, "labels": (body.get("metadata") or {}).get("labels", {})},
                    "spec": body["spec"],
                    "mut_spec": body.get("mut_spec", {}),
                    "status": {},
                },
                "initial_message_id": 1,
                "spawned_activation_id": f"act_{sid}",
            },
            status_code=201,
        )

    async def patch_session(request: Request) -> JSONResponse:
        sid = request.path_params["session_id"]
        body = await request.json()
        if (body.get("mut_spec") or {}).get("desired_phase") == "closed":
            state["closed"].append(sid)
        return JSONResponse({"metadata": {"id": sid}})

    async def patch_activation(request: Request) -> JSONResponse:
        aid = request.path_params["activation_id"]
        body = await request.json()
        if (body.get("mut_spec") or {}).get("desired_phase") == "cancelled":
            state["cancelled"].append(aid)
        return JSONResponse({"metadata": {"id": aid}})

    async def watch(request: Request) -> StreamingResponse:
        sid = request.query_params["session_id"]

        async def gen():
            def sse(rv: int, ev: dict) -> bytes:
                env = {
                    "resource_version": rv,
                    "event_seq": rv,
                    "event_id": f"ev_{rv}",
                    "session_id": sid,
                    "activation_id": f"act_{sid}",
                    "event": ev,
                }
                return f"id: {rv}\nevent: {ev['type']}\ndata: {json.dumps(env)}\n\n".encode()

            yield sse(1, {"type": "activation_scheduled", "node_id": "node-exp-1", "lease_epoch": 1})
            yield sse(2, {"type": "turn_started"})
            if "slow" in sid:
                await asyncio.sleep(5.0)
                return
            yield sse(
                3,
                {
                    "type": "tool_call_finished",
                    "call_id": "c1",
                    "name": "shell",
                    "success": True,
                    "duration_ms": 18,
                    "items": [],
                },
            )
            yield sse(
                4,
                {
                    "type": "turn_completed",
                    "response_id": "resp_1",
                    "duration_ms": 250,
                    "usage": {
                        "input_tokens": 100,
                        "output_tokens": 50,
                        "total_tokens": 150,
                        "output_tokens_details": {"reasoning_tokens": 10},
                    },
                    "items": [
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": '{"answer": 42}'}],
                        }
                    ],
                },
            )
            yield sse(
                5,
                {
                    "type": "activation_completed",
                    "usage": {
                        "input_tokens": 100,
                        "output_tokens": 50,
                        "total_tokens": 150,
                        "output_tokens_details": {"reasoning_tokens": 10},
                    },
                },
            )

        return StreamingResponse(gen(), media_type="text/event-stream")

    async def context(request: Request) -> JSONResponse:
        sid = request.path_params["session_id"]
        if "slow" in sid:
            items = []
        else:
            items = [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": '{"answer": 42}'}],
                }
            ]
        return JSONResponse(
            {"session_id": sid, "resource_version": 5, "effective_items": items, "local_batches": []}
        )

    app = Starlette(
        routes=[
            Route("/api/v1/cluster", get_cluster, methods=["GET"]),
            Route("/api/v1/cluster", patch_cluster, methods=["PATCH"]),
            Route("/api/v1/nodes", list_nodes, methods=["GET"]),
            Route("/api/v1/nodes/{node_id}", patch_node, methods=["PATCH"]),
            Route("/api/v1/sessions", create_session, methods=["POST"]),
            Route("/api/v1/sessions/{session_id}", patch_session, methods=["PATCH"]),
            Route("/api/v1/sessions/{session_id}/context", context, methods=["GET"]),
            Route("/api/v1/activations/{activation_id}", patch_activation, methods=["PATCH"]),
            Route("/api/v1/watch", watch, methods=["GET"]),
        ]
    )
    return app, state


async def test_eval_runner_sse_telemetry_timeout_cancel_and_trace_store(tmp_path: Path) -> None:
    mock_app, state = _build_mock_apiserver()
    transport = httpx.ASGITransport(app=mock_app)
    store = TraceStore(tmp_path / "traces.sqlite3")

    bundle = HarnessBundle(
        name="test-harness",
        model=ModelRequestSpec(name="gemini-3.8-flash", temperature=0.0),
        scheduling=SchedulingSpec(
            mode="floating",
            node_selector={"ragents.io/parallel-profile": "exp-1"},
        ),
        extensions=[SessionExtensionOverride(id="shell", enabled=True)],
        node_extension_overrides=[NodeExtensionOverrideSpec(id="shell", enabled=True)],
        node_interceptor_overrides=[NodeInterceptorOverrideSpec(id="rsi", enabled=True)],
        extra_interceptors=[{"id": "rsi", "driver": "webhook", "endpoint": "http://127.0.0.1:8787/hook"}],
        local_dev_extensions=[LocalDevExtensionSpec(id="local:probe", dir="/tmp/probe")],
    )
    suite = EvalSuite(
        suite_id="mock-suite",
        tasks=[
            EvalTask(
                task_id="fast-pass",
                split=EvalSplit.DEV,
                prompt="give 42",
                timeout_secs=5.0,
                verifier=VerifierSpec(assert_regex=[r'"answer":\s*42']),
            ),
            EvalTask(
                task_id="slow-timeout",
                split=EvalSplit.HOLDOUT,
                prompt="hang",
                timeout_secs=0.25,
                verifier=VerifierSpec(assert_regex=[r"42"]),
            ),
        ],
    )

    async with RagentsApiClient("http://mock.local", transport=transport) as client:
        cl = await client.get_cluster()
        assert cl["metadata"]["id"] == "cluster"
        await client.patch_cluster({"mut_spec": {"default_model": "gemini-3.8-flash"}})
        assert state["patched_cluster"] == [{"mut_spec": {"default_model": "gemini-3.8-flash"}}]

        summary, traces = await run_eval_suite(
            client,
            store,
            suite,
            bundle,
            suite_dir=tmp_path,
            concurrency=2,
        )

    assert len(state["patched_nodes"]) == 1
    nid, node_patch = state["patched_nodes"][0]
    assert nid == "node-exp-1"
    assert node_patch["mut_spec"]["extension_overrides"] == [{"id": "shell", "enabled": True}]
    assert node_patch["mut_spec"]["interceptor_overrides"] == [{"id": "rsi", "enabled": True}]
    assert node_patch["mut_spec"]["extra_interceptors"] == [
        {"id": "rsi", "driver": "webhook", "endpoint": "http://127.0.0.1:8787/hook"}
    ]
    assert node_patch["mut_spec"]["local_dev_extensions"] == [
        {"id": "local:probe", "dir": "/tmp/probe", "enabled": True, "config": {}}
    ]
    assert state["created"][0]["mut_spec"]["extensions"] == [{"id": "shell", "enabled": True}]

    assert summary.total_tasks == 2
    assert summary.passed_tasks == 1
    assert summary.dev.passed == 1
    assert summary.holdout.passed == 0
    assert summary.total_tokens == 150

    by_id = {t.task_id: t for t in traces}
    assert by_id["fast-pass"].passed is True
    assert by_id["fast-pass"].model_duration_ms_sum == 250
    assert by_id["fast-pass"].tool_duration_ms_sum == 18
    assert by_id["fast-pass"].node_id == "node-exp-1"

    assert by_id["slow-timeout"].passed is False
    assert by_id["slow-timeout"].timed_out is True
    assert any("slow-timeout" in aid for aid in state["cancelled"])
    assert len(state["closed"]) == 2

    failures = store.summarize_failures(summary.eval_run_id)
    assert failures["failed_count"] == 1
    assert "timeout" in failures["clusters"]
    detail = store.get_task_trace(by_id["fast-pass"].task_run_id)
    assert detail is not None
    assert len(detail["events"]) == 5
