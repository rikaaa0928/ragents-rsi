from __future__ import annotations

import json
from pathlib import Path

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from ragents_rsi.bundle import apply_mutation, load_bundle, save_bundle
from ragents_rsi.client import RagentsApiClient
from ragents_rsi.diagnoser import diagnose_eval_run
from ragents_rsi.improver import ImproverConfig, run_improvement_campaign
from ragents_rsi.models import (
    CandidateMutation,
    EvalSplit,
    EvalSuite,
    EvalTask,
    FailureCategory,
    HarnessBundle,
    ModelRequestSpec,
    PermissionDecision,
    PermissionPolicyLayerSpec,
    ProposerKind,
    RuleSetSpec,
    RunTrace,
    SchedulingSpec,
    Toleration,
    VerifierSpec,
)
from ragents_rsi.pareto import ParetoArchive
from ragents_rsi.proposer import compose_candidates
from ragents_rsi.trace_store import TraceStore


def test_apply_mutation_preserves_safety_and_toml_roundtrip(tmp_path: Path) -> None:
    base = HarnessBundle(
        name="exp-1",
        version="0.1.0",
        model=ModelRequestSpec(name="gemini-3.8-flash", temperature=0.3),
        system_prompt="Be helpful.",
        scheduling=SchedulingSpec(
            mode="floating",
            node_selector={"ragents.io/parallel-profile": "exp-1"},
            tolerations=[Toleration.parse("ragents.io/parallel=exp-1:no_schedule")],
        ),
        permissions=PermissionPolicyLayerSpec(
            deny_on_ask=True,
            file_read=RuleSetSpec(deny=["~/.ssh"], allow=["."], default=PermissionDecision.DENY),
        ),
        parallel_profile="exp-1",
    )

    mut = CandidateMutation(
        label="add-verify-skill",
        target_level="level1",
        rationale="Add verification skill",
        append_system_prompt="Verify before answering.",
        upsert_skills={"verify": "# Skill\nRun tests."},
        interceptor_overrides={"temperature": 0.0, "strip_markdown_fences": True},
    )
    cand = apply_mutation(base, mut, required_read_denies=["~/.ssh"])
    assert cand.parent_harness_id == base.harness_id()
    assert cand.version == "0.1.1"
    assert cand.permissions == base.permissions
    assert cand.scheduling == base.scheduling
    assert "Verify before answering." in (cand.system_prompt or "")

    toml_path = tmp_path / "cand.toml"
    save_bundle(cand, toml_path)
    reloaded = load_bundle(toml_path)
    assert reloaded.harness_id() == cand.harness_id()


def test_diagnoser_excludes_holdout_and_clusters_failures(tmp_path: Path) -> None:
    store = TraceStore(tmp_path / "traces.sqlite3")
    bundle = HarnessBundle(name="diag-base", model=ModelRequestSpec(name="gemini-3.8-flash"))
    suite = EvalSuite(
        suite_id="diag-suite",
        tasks=[
            EvalTask(task_id="dev-fmt", split=EvalSplit.DEV, prompt="DEV SECRET PROMPT"),
            EvalTask(task_id="holdout-secret", split=EvalSplit.HOLDOUT, prompt="HOLDOUT SECRET PROMPT"),
        ],
    )
    store.create_eval_run("eval_d1", "diag-suite", bundle)
    store.record_task_run(
        RunTrace(
            eval_run_id="eval_d1",
            task_run_id="tr_dev",
            harness_id=bundle.harness_id(),
            task_id="dev-fmt",
            split=EvalSplit.DEV,
            session_id="s1",
            terminal_phase="succeeded",
            passed=False,
            score=0.0,
            grader_summary="final_text matched forbidden regex '```'",
            final_text='```json\n{"ok": false}\n```',
            total_tokens=200,
            wall_time_ms=500,
        ),
        events=[
            {
                "event": {
                    "type": "tool_call_finished",
                    "call_id": "c1",
                    "name": "shell",
                    "success": False,
                    "duration_ms": 12,
                    "items": [{"output": "SyntaxError"}],
                }
            }
        ],
        effective_items=[],
    )
    store.record_task_run(
        RunTrace(
            eval_run_id="eval_d1",
            task_run_id="tr_ho",
            harness_id=bundle.harness_id(),
            task_id="holdout-secret",
            split=EvalSplit.HOLDOUT,
            session_id="s2",
            terminal_phase="succeeded",
            passed=False,
            score=0.0,
            grader_summary="verifier exit code 1 != expected 0",
            total_tokens=999,
            wall_time_ms=999,
        ),
        events=[],
        effective_items=[],
    )
    from ragents_rsi.eval_runner import summarize_traces

    traces = store.list_task_runs("eval_d1")
    store.finish_eval_run("eval_d1", summarize_traces("eval_d1", "diag-suite", bundle, traces))

    report = diagnose_eval_run(store, "eval_d1", suite=suite)
    dumped = report.model_dump_json()
    assert "holdout-secret" not in dumped
    assert "HOLDOUT SECRET PROMPT" not in dumped
    assert report.dev_total == 1
    assert report.clusters[0].category == FailureCategory.FORMAT_VIOLATION
    assert "shell(" in report.clusters[0].exemplars[0].tool_trace[0]


def test_pareto_archive_and_compose() -> None:
    b0 = HarnessBundle(name="base", system_prompt="base")
    b1 = HarnessBundle(name="acc", system_prompt="base", skills={"verify": "run tests"})
    b2 = HarnessBundle(name="fast", system_prompt="base", interceptor_overrides={"temperature": 0.0})

    from ragents_rsi.models import FrontierEntry

    e0 = FrontierEntry(
        harness_id=b0.harness_id(),
        harness_name=b0.name,
        eval_run_id="e0",
        iteration=0,
        dev_pass_rate=0.5,
        holdout_pass_rate=1.0,
        total_tokens=1000,
        avg_wall_time_ms=2000.0,
        passed_task_ids=["t1"],
        promoted=True,
        bundle=b0,
    )
    e1 = FrontierEntry(
        harness_id=b1.harness_id(),
        harness_name=b1.name,
        eval_run_id="e1",
        iteration=1,
        dev_pass_rate=0.5,
        holdout_pass_rate=1.0,
        total_tokens=900,
        avg_wall_time_ms=1900.0,
        passed_task_ids=["t1"],
        promoted=False,
        bundle=b1,
    )
    e2 = FrontierEntry(
        harness_id=b2.harness_id(),
        harness_name=b2.name,
        eval_run_id="e2",
        iteration=1,
        dev_pass_rate=0.5,
        holdout_pass_rate=1.0,
        total_tokens=700,
        avg_wall_time_ms=1200.0,
        passed_task_ids=["t2"],
        promoted=False,
        bundle=b2,
    )
    arch = ParetoArchive()
    arch.add(e0)
    arch.add(e1)
    arch.add(e2)

    front = arch.frontier()
    assert e0 not in front
    assert e2 in front

    # Broken 0-token infra-error entry must NEVER be chosen as a cost leader
    b_broken = HarnessBundle(name="broken")
    e_broken = FrontierEntry(
        harness_id=b_broken.harness_id(),
        harness_name=b_broken.name,
        eval_run_id="e_broken",
        iteration=1,
        dev_pass_rate=0.0,
        holdout_pass_rate=0.0,
        total_tokens=0,
        avg_wall_time_ms=10.0,
        infra_errors=2,
        passed_task_ids=[],
        promoted=False,
        bundle=b_broken,
    )
    arch.add(e_broken)

    pair = arch.find_complementary_pair()
    assert pair is not None
    assert e_broken not in pair
    comp = compose_candidates(pair[0], pair[1])
    assert comp is not None
    assert comp.target_level == "composed"
    assert "verify" in comp.upsert_skills or comp.interceptor_overrides


def _build_improver_mock_apiserver():
    meta_prompts: list[str] = []
    sessions_cfg: dict[str, dict] = {}

    async def create_session(request: Request) -> JSONResponse:
        body = await request.json()
        sid = body.get("session_id") or f"sess_{len(sessions_cfg)}"
        sessions_cfg[sid] = body
        labels = (body.get("metadata") or {}).get("labels") or {}
        if labels.get("rsi.role") == "meta-improver":
            meta_prompts.append(body["initial_message"]["content"][0]["text"])
        return JSONResponse(
            {
                "session": {
                    "metadata": {"id": sid, "labels": labels},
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
        return JSONResponse({"metadata": {"id": sid}})

    def _compute_reply(body: dict) -> tuple[str, int]:
        labels = (body.get("metadata") or {}).get("labels") or {}
        if labels.get("rsi.role") == "meta-improver":
            payload = {
                "diagnosis_summary": "dev tasks need strict json and verification skill",
                "mutations": [
                    {
                        "label": "meta-fix-both",
                        "target_level": "level1",
                        "rationale": "Enforce strict JSON output and pre-answer verification",
                        "expected_mechanism": "Fixes format and test verification errors",
                        "append_system_prompt": "OUTPUT CONTRACT: raw JSON only, verify tests.",
                        "upsert_skills": {"verify-before-finish": "Run checks before answering."},
                        "model": {"temperature": 0.0},
                    }
                ],
            }
            return json.dumps(payload), 120

        mut_spec = body["mut_spec"]
        sys_p = mut_spec.get("system_prompt") or ""
        task_id = labels.get("rsi.task_id", "")
        has_format = "OUTPUT CONTRACT" in sys_p
        has_verify = "verify-before-finish" in sys_p

        if task_id == "dev-fmt":
            ans = '{"x": 1}' if has_format else '```json\n{"x": 1}\n```'
            return ans, (80 if has_format else 150)
        if task_id == "dev-bug":
            ans = '{"fixed": true}' if has_verify else '{"fixed": false}'
            return ans, (90 if has_verify else 160)
        # Holdout task passes cleanly for clean rules
        return '{"ok": true}', 100

    async def watch(request: Request) -> StreamingResponse:
        sid = request.query_params["session_id"]
        body = sessions_cfg[sid]
        reply, tokens = _compute_reply(body)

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
            yield sse(
                3,
                {
                    "type": "turn_completed",
                    "response_id": "resp_1",
                    "duration_ms": 150,
                    "usage": {"input_tokens": tokens // 2, "output_tokens": tokens // 2, "total_tokens": tokens},
                    "items": [
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": reply}],
                        }
                    ],
                },
            )
            yield sse(
                4,
                {
                    "type": "activation_completed",
                    "usage": {"input_tokens": tokens // 2, "output_tokens": tokens // 2, "total_tokens": tokens},
                },
            )

        return StreamingResponse(gen(), media_type="text/event-stream")

    async def context(request: Request) -> JSONResponse:
        sid = request.path_params["session_id"]
        body = sessions_cfg[sid]
        reply, _ = _compute_reply(body)
        return JSONResponse(
            {
                "session_id": sid,
                "resource_version": 4,
                "effective_items": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": reply}],
                    }
                ],
                "local_batches": [],
            }
        )

    app = Starlette(
        routes=[
            Route("/api/v1/sessions", create_session, methods=["POST"]),
            Route("/api/v1/sessions/{session_id}", patch_session, methods=["PATCH"]),
            Route("/api/v1/sessions/{session_id}/context", context, methods=["GET"]),
            Route("/api/v1/watch", watch, methods=["GET"]),
        ]
    )
    return app, meta_prompts


async def test_improver_loop_heuristic_and_llm_session_with_blind_holdout(tmp_path: Path) -> None:
    mock_app, meta_prompts = _build_improver_mock_apiserver()
    transport = httpx.ASGITransport(app=mock_app)

    suite = EvalSuite(
        suite_id="phase2-mock-suite",
        tasks=[
            EvalTask(
                task_id="dev-fmt",
                split=EvalSplit.DEV,
                prompt="DEV FORMAT TASK",
                verifier=VerifierSpec(assert_regex=[r'^\{"x": 1\}$'], forbid_regex=[r"```"]),
            ),
            EvalTask(
                task_id="dev-bug",
                split=EvalSplit.DEV,
                prompt="DEV BUG TASK",
                verifier=VerifierSpec(assert_regex=[r'"fixed": true']),
            ),
            EvalTask(
                task_id="holdout-blind",
                split=EvalSplit.HOLDOUT,
                prompt="TOP_SECRET_HOLDOUT_PROMPT",
                verifier=VerifierSpec(assert_regex=[r'"ok": true']),
            ),
        ],
    )
    baseline = HarnessBundle(
        name="base",
        model=ModelRequestSpec(name="gemini-3.8-flash", temperature=0.2),
        system_prompt="Base prompt.",
    )

    # 1. Heuristic + compose campaign
    store1 = TraceStore(tmp_path / "t1.sqlite3")
    out_path1 = tmp_path / "best_heuristic.toml"
    async with RagentsApiClient("http://mock.local", transport=transport) as client:
        res1 = await run_improvement_campaign(
            client,
            store1,
            suite,
            baseline,
            suite_dir=tmp_path,
            config=ImproverConfig(
                iterations=2,
                candidates_per_iter=3,
                proposer=ProposerKind.HEURISTIC,
                probe_first=False,
                enable_compose=True,
                out_bundle_path=out_path1,
            ),
        )
    assert res1.baseline.dev_pass_rate == 0.0
    assert res1.best.dev_pass_rate == 1.0
    assert res1.best.holdout_pass_rate == 1.0
    assert any(it.target_level == "composed" and it.promoted for it in res1.iterations)
    assert out_path1.exists()
    assert store1.get_campaign(res1.campaign.campaign_id) is not None

    # 2. LLM-Session campaign (must withhold holdout prompt/ids from Meta-Agent)
    store2 = TraceStore(tmp_path / "t2.sqlite3")
    async with RagentsApiClient("http://mock.local", transport=transport) as client:
        res2 = await run_improvement_campaign(
            client,
            store2,
            suite,
            baseline,
            suite_dir=tmp_path,
            config=ImproverConfig(
                iterations=1,
                candidates_per_iter=2,
                proposer=ProposerKind.LLM_SESSION,
                probe_first=True,
                probe_max_tasks=2,
                enable_compose=False,
            ),
        )
    assert res2.best.dev_pass_rate == 1.0
    assert res2.best.holdout_pass_rate == 1.0
    assert len(meta_prompts) == 1
    assert "TOP_SECRET_HOLDOUT_PROMPT" not in meta_prompts[0]
    assert "holdout-blind" not in meta_prompts[0]
