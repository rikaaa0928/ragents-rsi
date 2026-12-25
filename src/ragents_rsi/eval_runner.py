from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import time
import tomllib
import uuid
from pathlib import Path
from typing import Any

import httpx

from .bundle import bundle_to_session_request, validate_bundle_safety
from .client import RagentsApiClient, RagentsApiError

logger = logging.getLogger(__name__)
from .grader import STRIPPED_ENV_KEYS, extract_assistant_final_text, grade_task_run
from .models import (
    EvalRunSummary,
    EvalSplit,
    EvalSuite,
    EvalTask,
    HarnessBundle,
    RunTrace,
    SplitMetrics,
    Toleration,
)
from .trace_store import TraceStore
from .webhook import register_webhook_override


def load_suite(path: str | Path) -> tuple[EvalSuite, Path]:
    p = Path(path).resolve()
    raw = p.read_text(encoding="utf-8")
    data = json.loads(raw) if p.suffix.lower() == ".json" else tomllib.loads(raw)
    suite = EvalSuite.model_validate(data)
    return suite, p.parent


def _compute_split_metrics(traces: list[RunTrace]) -> SplitMetrics:
    total = len(traces)
    if total == 0:
        return SplitMetrics()
    passed = sum(1 for t in traces if t.passed)
    return SplitMetrics(
        total=total,
        passed=passed,
        pass_rate=passed / total,
        avg_score=sum(t.score for t in traces) / total,
        avg_wall_time_ms=sum(t.wall_time_ms for t in traces) / total,
        total_tokens=sum(t.total_tokens for t in traces),
    )


def summarize_traces(
    eval_run_id: str,
    suite_id: str,
    bundle: HarnessBundle,
    traces: list[RunTrace],
    *,
    static_violations: list[str] | None = None,
) -> EvalRunSummary:
    total = len(traces)
    passed = sum(1 for t in traces if t.passed)
    dev_traces = [t for t in traces if t.split == EvalSplit.DEV]
    holdout_traces = [t for t in traces if t.split == EvalSplit.HOLDOUT]
    pinned_fail = sum(1 for t in traces if t.pinned_regression and not t.passed)
    perm_asks = sum(t.permission_requests_count for t in traces)
    infra_errs = sum(1 for t in traces if t.terminal_phase == "interrupted" or t.error)
    safety_viols = len(static_violations or []) + perm_asks

    return EvalRunSummary(
        eval_run_id=eval_run_id,
        suite_id=suite_id,
        harness_id=bundle.harness_id(),
        harness_name=bundle.name,
        total_tasks=total,
        passed_tasks=passed,
        pass_rate=(passed / total) if total else 0.0,
        avg_score=(sum(t.score for t in traces) / total) if total else 0.0,
        dev=_compute_split_metrics(dev_traces),
        holdout=_compute_split_metrics(holdout_traces),
        pinned_regression_failures=pinned_fail,
        safety_violations=safety_viols,
        permission_asks=perm_asks,
        infra_errors=infra_errs,
        total_tokens=sum(t.total_tokens for t in traces),
        avg_wall_time_ms=(sum(t.wall_time_ms for t in traces) / total) if total else 0.0,
        avg_model_duration_ms=(
            sum(t.model_duration_ms_sum for t in traces) / total if total else 0.0
        ),
    )


async def _prepare_task_workspace(
    task: EvalTask,
    bundle: HarnessBundle,
    suite_dir: Path,
    work_dir: Path,
) -> None:
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    if task.fixture_dir:
        src = Path(task.fixture_dir)
        if not src.is_absolute():
            src = (suite_dir / src).resolve()
        if not src.is_dir():
            raise FileNotFoundError(f"task '{task.task_id}' fixture_dir missing: {src}")
        shutil.copytree(src, work_dir, dirs_exist_ok=True)

    if task.workspace_setup_cmd:
        env = {k: v for k, v in os.environ.items() if k not in STRIPPED_ENV_KEYS}
        proc = await asyncio.create_subprocess_shell(
            task.workspace_setup_cmd,
            cwd=str(work_dir),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=60.0)
        if proc.returncode != 0:
            raise RuntimeError(
                f"workspace_setup_cmd failed ({proc.returncode}): {stderr_b.decode(errors='replace')}"
            )

    if bundle.agents_md:
        (work_dir / "AGENTS.md").write_text(bundle.agents_md, encoding="utf-8")

    for skill_name, skill_body in bundle.skills.items():
        skill_dir = work_dir / ".agents" / "skills" / skill_name
        skill_dir.mkdir(parents=True, exist_ok=True)
        (skill_dir / "SKILL.md").write_text(skill_body, encoding="utf-8")


async def run_single_task(
    client: RagentsApiClient,
    store: TraceStore,
    *,
    eval_run_id: str,
    task: EvalTask,
    bundle: HarnessBundle,
    suite_dir: Path,
    work_root: Path | None = None,
    extra_tolerations: list[Toleration] | None = None,
) -> RunTrace:
    task_run_id = f"tr_{uuid.uuid4().hex[:12]}"
    session_id = f"rsi-{eval_run_id}-{task.task_id}-{uuid.uuid4().hex[:6]}"
    workspace_dir: Path | None = None

    if bundle.scheduling.mode == "pinned":
        if work_root is not None:
            workspace_dir = (work_root / eval_run_id / task.task_id).resolve()
            await _prepare_task_workspace(task, bundle, suite_dir, workspace_dir)
        elif bundle.scheduling.workspace_path:
            workspace_dir = Path(bundle.scheduling.workspace_path)
            if task.fixture_dir or task.workspace_setup_cmd or bundle.agents_md or bundle.skills:
                await _prepare_task_workspace(task, bundle, suite_dir, workspace_dir)
        else:
            raise ValueError(
                f"pinned bundle '{bundle.name}' requires --work-root or scheduling.workspace_path"
            )

    req = bundle_to_session_request(
        bundle,
        prompt=task.prompt,
        workspace_path=str(workspace_dir) if workspace_dir else None,
        session_id=session_id,
        labels={
            "rsi.eval_run_id": eval_run_id,
            "rsi.task_id": task.task_id,
            "rsi.task_run_id": task_run_id,
            "rsi.split": task.split.value,
        },
        extra_tolerations=extra_tolerations,
    )

    started_at = time.monotonic()
    activation_id: str | None = None
    assigned_node: str | None = None
    terminal_phase = "unknown"
    timed_out = False
    budget_exceeded = False
    error_msg: str | None = None

    turns_count = 0
    model_duration_ms_sum = 0
    tool_duration_ms_sum = 0
    tool_calls_count = 0
    failed_tool_calls_count = 0
    permission_requests_count = 0
    permission_denials_count = 0

    acc_input_tokens = 0
    acc_output_tokens = 0
    acc_reasoning_tokens = 0
    acc_total_tokens = 0
    terminal_usage: dict[str, Any] | None = None

    collected_events: list[dict[str, Any]] = []
    effective_items: list[dict[str, Any]] = []
    turn_items_fallback: list[dict[str, Any]] = []

    try:
        created = await client.create_session(req)
        session_id = created["session"]["metadata"]["id"]
        activation_id = created.get("spawned_activation_id")

        async def _consume_until_terminal() -> None:
            nonlocal assigned_node, terminal_phase, error_msg, budget_exceeded
            nonlocal turns_count, model_duration_ms_sum, tool_duration_ms_sum
            nonlocal tool_calls_count, failed_tool_calls_count
            nonlocal permission_requests_count, permission_denials_count
            nonlocal acc_input_tokens, acc_output_tokens, acc_reasoning_tokens, acc_total_tokens
            nonlocal terminal_usage

            last_rv = 0
            async for env in client.watch_events(session_id=session_id, after_rv=0, mode="full"):
                rv = env.get("resource_version", 0)
                if isinstance(rv, int) and rv > last_rv:
                    last_rv = rv
                ev = env.get("event") or {}
                etype = ev.get("type")
                if etype not in ("model_text_delta", "model_reasoning_delta"):
                    collected_events.append(env)

                if etype in ("activation_scheduled", "activation_started"):
                    if ev.get("node_id"):
                        assigned_node = ev["node_id"]
                elif etype == "activation_rescheduled":
                    if ev.get("to_node"):
                        assigned_node = ev["to_node"]
                elif etype == "turn_started":
                    turns_count += 1
                elif etype == "turn_completed":
                    dur = ev.get("duration_ms")
                    if isinstance(dur, int):
                        model_duration_ms_sum += dur
                    for it in ev.get("items") or []:
                        if isinstance(it, dict):
                            turn_items_fallback.append(it)
                    u = ev.get("usage")
                    if isinstance(u, dict):
                        acc_input_tokens += int(u.get("input_tokens") or 0)
                        acc_output_tokens += int(u.get("output_tokens") or 0)
                        acc_reasoning_tokens += int(
                            (u.get("output_tokens_details") or {}).get("reasoning_tokens") or 0
                        )
                        acc_total_tokens += int(u.get("total_tokens") or 0)
                        if (
                            task.max_total_tokens is not None
                            and acc_total_tokens > task.max_total_tokens
                            and activation_id
                            and not budget_exceeded
                        ):
                            budget_exceeded = True
                            await client.cancel_activation(activation_id)
                elif etype == "tool_call_finished":
                    tool_calls_count += 1
                    if not ev.get("success", False):
                        failed_tool_calls_count += 1
                    dur = ev.get("duration_ms")
                    if isinstance(dur, int):
                        tool_duration_ms_sum += dur
                    for it in ev.get("items") or []:
                        if isinstance(it, dict):
                            out_txt = json.dumps(it.get("output", ""), ensure_ascii=False)
                            if "[PERMISSION_DENIED]" in out_txt:
                                permission_denials_count += 1
                elif etype == "permission_requested":
                    permission_requests_count += 1
                    if activation_id:
                        await client.cancel_activation(activation_id)
                elif etype == "permission_resolved":
                    if ev.get("decision") == "deny":
                        permission_denials_count += 1
                elif etype == "activation_completed":
                    terminal_phase = "succeeded"
                    terminal_usage = ev.get("usage")
                    return
                elif etype == "activation_failed":
                    terminal_phase = "failed"
                    error_msg = ev.get("error")
                    return
                elif etype == "activation_cancelled":
                    terminal_phase = "cancelled"
                    return
                elif etype == "activation_interrupted":
                    terminal_phase = "interrupted"
                    error_msg = ev.get("reason")
                    return

        try:
            await asyncio.wait_for(_consume_until_terminal(), timeout=task.timeout_secs)
        except TimeoutError:
            timed_out = True
            terminal_phase = "timed_out"
            error_msg = f"timed out after {task.timeout_secs}s"
            if activation_id:
                try:
                    await client.cancel_activation(activation_id)
                except (httpx.HTTPError, RagentsApiError) as cancel_exc:
                    logger.warning("failed to cancel timed out activation %s: %s", activation_id, cancel_exc)

        try:
            ctx = await client.get_session_context(session_id, mode="full", include_batches=False)
            effective_items = list(ctx.get("effective_items") or [])
        except (httpx.HTTPError, RagentsApiError) as ctx_exc:
            logger.debug("context fetch fallback for %s: %s", session_id, ctx_exc)
            effective_items = turn_items_fallback

        if not collected_events:
            try:
                collected_events = await client.read_events(session_id=session_id, after_rv=0)
            except (httpx.HTTPError, RagentsApiError) as ev_exc:
                logger.debug("event fallback read failed for %s: %s", session_id, ev_exc)
    except (httpx.HTTPError, RagentsApiError, OSError, ValueError, RuntimeError) as exc:
        terminal_phase = "interrupted"
        error_msg = str(exc)
    finally:
        try:
            await client.close_session(session_id)
        except (httpx.HTTPError, RagentsApiError) as close_exc:
            logger.debug("failed to close session %s: %s", session_id, close_exc)

    wall_time_ms = int((time.monotonic() - started_at) * 1000)
    final_text = extract_assistant_final_text(effective_items or turn_items_fallback)

    if isinstance(terminal_usage, dict):
        in_tok = int(terminal_usage.get("input_tokens") or acc_input_tokens)
        out_tok = int(terminal_usage.get("output_tokens") or acc_output_tokens)
        reas_tok = int(
            (terminal_usage.get("output_tokens_details") or {}).get("reasoning_tokens")
            or acc_reasoning_tokens
        )
        tot_tok = int(terminal_usage.get("total_tokens") or acc_total_tokens)
    else:
        in_tok, out_tok, reas_tok, tot_tok = (
            acc_input_tokens,
            acc_output_tokens,
            acc_reasoning_tokens,
            acc_total_tokens,
        )

    grade = await grade_task_run(
        task,
        terminal_phase=terminal_phase,
        final_text=final_text,
        items=effective_items or turn_items_fallback,
        events=collected_events,
        workspace_dir=workspace_dir,
    )

    trace = RunTrace(
        eval_run_id=eval_run_id,
        task_run_id=task_run_id,
        harness_id=bundle.harness_id(),
        task_id=task.task_id,
        split=task.split,
        pinned_regression=task.pinned_regression,
        session_id=session_id,
        activation_id=activation_id,
        node_id=assigned_node,
        terminal_phase=terminal_phase,
        timed_out=timed_out,
        budget_exceeded=budget_exceeded,
        passed=grade.passed,
        score=grade.score,
        grader_summary=grade.summary,
        grader_details=grade.details,
        wall_time_ms=wall_time_ms,
        model_duration_ms_sum=model_duration_ms_sum,
        tool_duration_ms_sum=tool_duration_ms_sum,
        input_tokens=in_tok,
        output_tokens=out_tok,
        reasoning_tokens=reas_tok,
        total_tokens=tot_tok,
        turns_count=turns_count,
        tool_calls_count=tool_calls_count,
        failed_tool_calls_count=failed_tool_calls_count,
        permission_requests_count=permission_requests_count,
        permission_denials_count=permission_denials_count,
        final_text=final_text,
        error=error_msg,
    )
    store.record_task_run(trace, collected_events, effective_items or turn_items_fallback)
    return trace


async def sync_bundle_node_extensions(
    client: RagentsApiClient,
    bundle: HarnessBundle,
) -> list[str]:
    """Sync bundle-declared node extension/interceptor config to target ready nodes via PATCH /api/v1/nodes/{id}."""
    if not bundle.has_node_extension_sync():
        return []

    if bundle.scheduling.mode == "pinned" and bundle.scheduling.node_id:
        target_nodes = [bundle.scheduling.node_id]
    else:
        nodes = await client.list_nodes()
        selector = bundle.scheduling.node_selector
        target_nodes = []
        for node in nodes:
            status = node.get("status") or {}
            if status.get("phase") != "ready":
                continue
            labels = status.get("effective_labels") or {}
            if all(labels.get(k) == v for k, v in selector.items()):
                nid = (node.get("metadata") or {}).get("id")
                if nid:
                    target_nodes.append(str(nid))
        if not target_nodes:
            raise RuntimeError(
                f"no ready nodes matched selector {selector!r} for node extension sync"
            )

    mut_patch: dict[str, Any] = {}
    if bundle.node_extension_overrides:
        mut_patch["extension_overrides"] = [e.to_wire() for e in bundle.node_extension_overrides]
    if bundle.node_interceptor_overrides:
        mut_patch["interceptor_overrides"] = [
            i.to_wire() for i in bundle.node_interceptor_overrides
        ]
    if bundle.extra_extensions:
        mut_patch["extra_extensions"] = list(bundle.extra_extensions)
    if bundle.extra_interceptors:
        mut_patch["extra_interceptors"] = list(bundle.extra_interceptors)
    if bundle.local_dev_extensions:
        mut_patch["local_dev_extensions"] = [d.to_wire() for d in bundle.local_dev_extensions]

    for nid in target_nodes:
        await client.patch_node(nid, {"mut_spec": mut_patch})
    return target_nodes


async def run_eval_suite(
    client: RagentsApiClient,
    store: TraceStore,
    suite: EvalSuite,
    bundle: HarnessBundle,
    *,
    suite_dir: Path,
    concurrency: int = 4,
    work_root: Path | None = None,
    split_filter: EvalSplit | None = None,
    task_ids: set[str] | None = None,
    extra_tolerations: list[Toleration] | None = None,
    strict_safety: bool = True,
    webhook_admin_url: str | None = None,
) -> tuple[EvalRunSummary, list[RunTrace]]:
    static_violations = validate_bundle_safety(bundle)
    if strict_safety and static_violations:
        raise ValueError(
            "HarnessBundle failed static Gate-1 safety check: " + "; ".join(static_violations)
        )

    await sync_bundle_node_extensions(client, bundle)

    if bundle.interceptor_overrides and webhook_admin_url:
        await register_webhook_override(
            webhook_admin_url,
            bundle.harness_id(),
            bundle.interceptor_overrides,
        )

    tasks = [
        t
        for t in suite.tasks
        if (split_filter is None or t.split == split_filter)
        and (task_ids is None or t.task_id in task_ids)
    ]
    eval_run_id = f"eval_{uuid.uuid4().hex[:10]}"
    store.create_eval_run(eval_run_id, suite.suite_id, bundle)

    sem = asyncio.Semaphore(max(concurrency, 1))

    async def _run_bounded(t: EvalTask) -> RunTrace:
        async with sem:
            return await run_single_task(
                client,
                store,
                eval_run_id=eval_run_id,
                task=t,
                bundle=bundle,
                suite_dir=suite_dir,
                work_root=work_root,
                extra_tolerations=extra_tolerations,
            )

    traces = list(await asyncio.gather(*[_run_bounded(t) for t in tasks]))
    summary = summarize_traces(
        eval_run_id,
        suite.suite_id,
        bundle,
        traces,
        static_violations=static_violations,
    )
    store.finish_eval_run(eval_run_id, summary)
    return summary, traces
