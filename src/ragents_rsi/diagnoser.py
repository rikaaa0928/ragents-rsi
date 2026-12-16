from __future__ import annotations

import json
from typing import Any

from .models import (
    DiagnosisReport,
    EvalSplit,
    EvalSuite,
    FailureCategory,
    FailureCluster,
    FailureExemplar,
    RunTrace,
)
from .trace_store import TraceStore

_CATEGORY_LEVERS: dict[FailureCategory, list[str]] = {
    FailureCategory.FORMAT_VIOLATION: [
        "level1:system_prompt: enforce strict output schema with no markdown fences or extra prose",
        "level2:interceptor_overrides: enable strip_markdown_fences or adjust temperature=0.0",
    ],
    FailureCategory.TOOL_ERROR_LOOP: [
        "level1:skills: add verification & tool-recovery workflow skill before answering",
        "level1:agents_md: instruct concise diagnostic checks before modifying files",
    ],
    FailureCategory.PERMISSION_DENIED: [
        "level1:system_prompt: constrain file/shell actions strictly to workspace relative paths ('.') and $TMPDIR",
    ],
    FailureCategory.TIMEOUT: [
        "level1:model: lower reasoning effort or switch to faster/more decisive model config",
        "level1:system_prompt: instruct direct verification without redundant exploration loops",
    ],
    FailureCategory.TOKEN_BUDGET_EXCEEDED: [
        "level1:model: cap max_output_tokens or lower reasoning effort",
        "level1:system_prompt: instruct concise outputs and targeted file reads",
    ],
    FailureCategory.ACTIVATION_ERROR: [
        "level1:model: verify supported model/reasoning parameters",
        "level2:interceptor_overrides: normalize request_body parameters",
    ],
    FailureCategory.VERIFIER_ASSERTION_FAILED: [
        "level1:skills: add pre-answer test & edge-case verification checklist",
        "level1:system_prompt: require running available tests and checking boundary cases before concluding",
    ],
    FailureCategory.OTHER: [
        "level1:system_prompt: clarify task completion criteria",
    ],
}


def _truncate(text: str, limit: int = 600) -> str:
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit] + "...[truncated]"


def _extract_tool_trace(
    events: list[dict[str, Any]],
    effective_items: list[dict[str, Any]],
    *,
    max_entries: int = 12,
) -> list[str]:
    steps: list[str] = []
    call_args_by_id: dict[str, str] = {}
    call_outs_by_id: dict[str, str] = {}

    for item in effective_items:
        itype = item.get("type")
        if itype == "function_call":
            cid = str(item.get("call_id") or "")
            args = _truncate(str(item.get("arguments") or ""), 160)
            if cid:
                call_args_by_id[cid] = args
        elif itype == "function_call_output":
            cid = str(item.get("call_id") or "")
            out = item.get("output")
            out_s = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
            if cid:
                call_outs_by_id[cid] = _truncate(out_s, 180)

    for env in events:
        ev = env.get("event") or {}
        if ev.get("type") == "tool_call_finished":
            name = str(ev.get("name") or "unknown")
            cid = str(ev.get("call_id") or "")
            ok = bool(ev.get("success", False))
            dur = ev.get("duration_ms")
            args = call_args_by_id.get(cid, "")
            out_snippet = call_outs_by_id.get(cid, "")
            if not out_snippet:
                for it in ev.get("items") or []:
                    if isinstance(it, dict) and it.get("output") is not None:
                        out_snippet = _truncate(str(it.get("output")), 180)
                        break
            status = "ok" if ok else "FAIL"
            dur_s = f" {dur}ms" if isinstance(dur, int) else ""
            entry = f"{name}({args}) -> {status}{dur_s}"
            if out_snippet and not ok:
                entry += f" | {out_snippet}"
            steps.append(entry)
            if len(steps) >= max_entries:
                break

    if not steps and call_args_by_id:
        for cid, args in list(call_args_by_id.items())[:max_entries]:
            out = call_outs_by_id.get(cid, "")
            steps.append(f"call({args}) -> {out}")
    return steps


def _classify_failure(trace: RunTrace) -> FailureCategory:
    if trace.timed_out:
        return FailureCategory.TIMEOUT
    if trace.budget_exceeded:
        return FailureCategory.TOKEN_BUDGET_EXCEEDED
    if trace.permission_requests_count > 0 or trace.permission_denials_count > 0:
        return FailureCategory.PERMISSION_DENIED
    if trace.terminal_phase != "succeeded":
        return FailureCategory.ACTIVATION_ERROR

    summary_lower = trace.grader_summary.lower()
    details_txt = json.dumps(trace.grader_details, ensure_ascii=False).lower()
    has_fence_or_prose_json = "```" in trace.final_text
    if (
        "forbidden regex" in summary_lower
        or "jsondecodeerror" in details_txt
        or has_fence_or_prose_json
    ):
        return FailureCategory.FORMAT_VIOLATION

    if trace.failed_tool_calls_count >= 2:
        return FailureCategory.TOOL_ERROR_LOOP

    if (
        "verifier exit code" in summary_lower
        or "missing required regex" in summary_lower
        or "assert" in details_txt
    ):
        return FailureCategory.VERIFIER_ASSERTION_FAILED

    return FailureCategory.OTHER


def diagnose_eval_run(
    store: TraceStore,
    eval_run_id: str,
    *,
    suite: EvalSuite | None = None,
    max_exemplars_per_cluster: int = 3,
) -> DiagnosisReport:
    """Analyze DEV-split runs only (strictly blind to holdout split)."""
    run = store.get_eval_run(eval_run_id)
    if not run or not run["summary"]:
        raise ValueError(f"EvalRun '{eval_run_id}' not found or incomplete")

    summary = run["summary"]
    task_prompts: dict[str, str] = {}
    if suite is not None:
        task_prompts = {t.task_id: t.prompt for t in suite.tasks if t.split == EvalSplit.DEV}

    dev_details = store.list_task_traces_with_details(eval_run_id, split=EvalSplit.DEV)
    grouped: dict[FailureCategory, list[tuple[RunTrace, list[dict[str, Any]], list[dict[str, Any]]]]] = {}

    for rec in dev_details:
        tr: RunTrace = rec["trace"]
        if not tr.passed:
            cat = _classify_failure(tr)
            grouped.setdefault(cat, []).append((tr, rec["events"], rec["effective_items"]))

    clusters: list[FailureCluster] = []
    hypotheses: list[str] = []

    for cat, items in sorted(grouped.items(), key=lambda kv: (-len(kv[1]), kv[0].value)):
        exemplars: list[FailureExemplar] = []
        for tr, evs, eff_items in items[:max_exemplars_per_cluster]:
            verifier_blob = ""
            if tr.grader_details:
                stderr = str(tr.grader_details.get("stderr") or "").strip()
                stdout = str(tr.grader_details.get("stdout") or "").strip()
                verifier_blob = _truncate("\n".join(x for x in (stderr, stdout) if x), 500)

            exemplars.append(
                FailureExemplar(
                    task_run_id=tr.task_run_id,
                    task_id=tr.task_id,
                    category=cat,
                    prompt_excerpt=_truncate(task_prompts.get(tr.task_id, ""), 300),
                    terminal_phase=tr.terminal_phase,
                    grader_summary=tr.grader_summary,
                    turns_count=tr.turns_count,
                    tool_calls_count=tr.tool_calls_count,
                    failed_tool_calls_count=tr.failed_tool_calls_count,
                    permission_denials_count=tr.permission_denials_count,
                    total_tokens=tr.total_tokens,
                    wall_time_ms=tr.wall_time_ms,
                    tool_trace=_extract_tool_trace(evs, eff_items),
                    final_text_excerpt=_truncate(tr.final_text, 400),
                    verifier_excerpt=verifier_blob,
                    error=tr.error,
                )
            )
        levers = list(_CATEGORY_LEVERS.get(cat, []))
        clusters.append(
            FailureCluster(
                category=cat,
                count=len(items),
                task_ids=[tr.task_id for tr, _, _ in items],
                suggested_levers=levers,
                exemplars=exemplars,
            )
        )
        hypotheses.append(
            f"{len(items)} dev task(s) failed with {cat.value} ({', '.join(tr.task_id for tr, _, _ in items)}): "
            f"try {levers[0] if levers else 'targeted prompt refinement'}"
        )

    dev_traces_sorted = sorted(
        [rec["trace"] for rec in dev_details],
        key=lambda t: (t.total_tokens, t.wall_time_ms),
        reverse=True,
    )
    cost_bottlenecks = [
        {
            "task_id": t.task_id,
            "passed": t.passed,
            "total_tokens": t.total_tokens,
            "wall_time_ms": t.wall_time_ms,
            "turns_count": t.turns_count,
            "tool_calls_count": t.tool_calls_count,
        }
        for t in dev_traces_sorted[:3]
    ]

    if not clusters and dev_traces_sorted:
        hypotheses.append(
            "All dev tasks passed; focus on Pareto cost/latency reduction "
            f"(top token consumer: {dev_traces_sorted[0].task_id} at {dev_traces_sorted[0].total_tokens} tokens)."
        )

    return DiagnosisReport(
        eval_run_id=eval_run_id,
        harness_id=summary.harness_id,
        harness_name=summary.harness_name,
        analyzed_split="dev",
        dev_passed=summary.dev.passed,
        dev_total=summary.dev.total,
        dev_pass_rate=summary.dev.pass_rate,
        total_tokens=summary.total_tokens,
        avg_wall_time_ms=summary.avg_wall_time_ms,
        clusters=clusters,
        cost_bottlenecks=cost_bottlenecks,
        hypotheses=hypotheses,
    )
