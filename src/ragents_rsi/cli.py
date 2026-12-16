from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Annotated

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from .bundle import load_bundle, validate_bundle_safety
from .client import ParallelSupervisorClient, RagentsApiClient
from .diagnoser import diagnose_eval_run
from .eval_runner import load_suite, run_eval_suite
from .gates import evaluate_promotion_gates
from .improver import ImproverConfig, run_improvement_campaign
from .models import EvalSplit, GatePolicy, ProposerKind, Toleration
from .trace_store import TraceStore
from .webhook import (
    WebhookRouteConfig,
    WebhookRouteRegistry,
    create_webhook_app,
    load_webhook_routes,
)

app = typer.Typer(help="ragents-rsi: External RSI Evaluation, Telemetry, Gates & Interceptor CLI")
eval_app = typer.Typer(help="Run and compare benchmark evaluations against ragents-apiserver")
trace_app = typer.Typer(help="Inspect stored traces, failure clusters, and diagnostics")
bundle_app = typer.Typer(help="Inspect and statically audit HarnessBundles")
parallel_app = typer.Typer(help="Query and control ragents-daemon ParallelSupervisor")
webhook_app = typer.Typer(help="Serve Level-2 DaemonInterceptor HTTP/UDS webhook")
improve_app = typer.Typer(help="Run automated Propose-Probe-Compose RSI improvement campaigns")
campaign_app = typer.Typer(help="Inspect stored RSI improvement campaigns")

app.add_typer(eval_app, name="eval")
app.add_typer(trace_app, name="trace")
app.add_typer(bundle_app, name="bundle")
app.add_typer(parallel_app, name="parallel")
app.add_typer(webhook_app, name="webhook")
app.add_typer(improve_app, name="improve")
app.add_typer(campaign_app, name="campaign")

console = Console()


def _default_server() -> str:
    return os.environ.get("RAGENTS_SERVER_URL", "http://127.0.0.1:8080")


def _default_token() -> str | None:
    return os.environ.get("RAGENTS_AUTH_TOKEN") or None


def _default_socket() -> Path:
    if env_sock := os.environ.get("RAGENTS_PARALLEL_SOCKET"):
        return Path(env_sock).expanduser()
    return Path("~/.config/ragents/parallel-supervisor.sock").expanduser()


@bundle_app.command("check")
def bundle_check(
    bundle_path: Annotated[
        Path, typer.Argument(..., exists=True, help="Path to HarnessBundle TOML/JSON")
    ],
    required_deny: Annotated[list[str] | None, typer.Option("--require-deny")] = None,
) -> None:
    b = load_bundle(bundle_path)
    violations = validate_bundle_safety(b, required_read_denies=required_deny or [])
    console.print(f"harness_id: [bold]{b.harness_id()}[/bold] (name={b.name}, version={b.version})")
    if violations:
        for v in violations:
            console.print(f"[red]VIOLATION:[/red] {v}")
        raise typer.Exit(code=1)
    console.print("[green]Gate-1 static safety checks passed.[/green]")


@eval_app.command("run")
def eval_run(
    suite_path: Annotated[
        Path, typer.Option("--suite", exists=True, help="Benchmark suite TOML/JSON")
    ],
    bundle_path: Annotated[
        Path, typer.Option("--bundle", exists=True, help="HarnessBundle TOML/JSON")
    ],
    server: Annotated[
        str | None, typer.Option("--server", help="ragents-apiserver base URL")
    ] = None,
    auth_token: Annotated[str | None, typer.Option("--auth-token")] = None,
    db_path: Annotated[Path, typer.Option("--db")] = Path(".rsi-data/traces.sqlite3"),
    work_root: Annotated[
        Path | None, typer.Option("--work-root", help="Workspace root for pinned tasks")
    ] = None,
    concurrency: Annotated[int, typer.Option("--concurrency")] = 4,
    split: Annotated[EvalSplit | None, typer.Option("--split")] = None,
    toleration: Annotated[list[str] | None, typer.Option("--toleration")] = None,
    allow_unsafe: Annotated[bool, typer.Option("--allow-unsafe")] = False,
    baseline_run: Annotated[str | None, typer.Option("--baseline-run")] = None,
    webhook_admin_url: Annotated[str | None, typer.Option("--webhook-admin-url")] = None,
) -> None:
    resolved_server = server or _default_server()
    resolved_token = auth_token if auth_token is not None else _default_token()
    suite, suite_dir = load_suite(suite_path)
    bundle = load_bundle(bundle_path)
    store = TraceStore(db_path)
    extra_tols = [Toleration.parse(t) for t in (toleration or [])]

    async def _go() -> None:
        async with RagentsApiClient(resolved_server, auth_token=resolved_token) as client:
            summary, traces = await run_eval_suite(
                client,
                store,
                suite,
                bundle,
                suite_dir=suite_dir,
                concurrency=concurrency,
                work_root=work_root,
                split_filter=split,
                extra_tolerations=extra_tols,
                strict_safety=not allow_unsafe,
                webhook_admin_url=webhook_admin_url,
            )

        table = Table(title=f"EvalRun {summary.eval_run_id} ({bundle.name} / {bundle.harness_id()})")
        table.add_column("Task")
        table.add_column("Split")
        table.add_column("Node")
        table.add_column("Phase")
        table.add_column("Passed")
        table.add_column("Tokens", justify="right")
        table.add_column("Wall(ms)", justify="right")
        table.add_column("Model(ms)", justify="right")
        table.add_column("Summary")
        for tr in traces:
            table.add_row(
                tr.task_id,
                tr.split.value,
                tr.node_id or "-",
                tr.terminal_phase,
                "[green]PASS[/green]" if tr.passed else "[red]FAIL[/red]",
                str(tr.total_tokens),
                str(tr.wall_time_ms),
                str(tr.model_duration_ms_sum),
                tr.grader_summary,
            )
        console.print(table)
        console.print(
            f"Overall: {summary.passed_tasks}/{summary.total_tasks} ({summary.pass_rate:.1%}) | "
            f"dev={summary.dev.passed}/{summary.dev.total} | "
            f"holdout={summary.holdout.passed}/{summary.holdout.total} | "
            f"tokens={summary.total_tokens}"
        )

        if baseline_run:
            base = store.get_eval_run(baseline_run)
            if not base or not base["summary"]:
                console.print(f"[red]Baseline run '{baseline_run}' not found.[/red]")
                raise typer.Exit(code=2)
            base_traces = store.list_task_runs(baseline_run)
            report = evaluate_promotion_gates(
                bundle,
                summary,
                traces,
                baseline_summary=base["summary"],
                baseline_traces=base_traces,
            )
            store.finish_eval_run(summary.eval_run_id, summary, report)
            console.print(json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False))
            if not report.promoted:
                raise typer.Exit(code=1)

    asyncio.run(_go())


@eval_app.command("compare")
def eval_compare(
    candidate_run: Annotated[str, typer.Option("--candidate")],
    baseline_run: Annotated[str | None, typer.Option("--baseline")] = None,
    db_path: Annotated[Path, typer.Option("--db")] = Path(".rsi-data/traces.sqlite3"),
    max_holdout_drop: Annotated[float, typer.Option("--max-holdout-drop")] = 0.0,
    allow_same_pareto: Annotated[bool, typer.Option("--allow-same-pareto")] = False,
) -> None:
    store = TraceStore(db_path)
    cand = store.get_eval_run(candidate_run)
    if not cand or not cand["summary"]:
        console.print(f"[red]Candidate run '{candidate_run}' not found.[/red]")
        raise typer.Exit(code=1)
    cand_traces = store.list_task_runs(candidate_run)

    base_summary = None
    base_traces = None
    if baseline_run:
        base = store.get_eval_run(baseline_run)
        if not base or not base["summary"]:
            console.print(f"[red]Baseline run '{baseline_run}' not found.[/red]")
            raise typer.Exit(code=1)
        base_summary = base["summary"]
        base_traces = store.list_task_runs(baseline_run)

    policy = GatePolicy(
        max_holdout_drop=max_holdout_drop,
        require_strict_pareto_or_pass_gain=not allow_same_pareto,
    )
    report = evaluate_promotion_gates(
        cand["bundle"],
        cand["summary"],
        cand_traces,
        baseline_summary=base_summary,
        baseline_traces=base_traces,
        policy=policy,
    )
    console.print(json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False))
    if not report.promoted:
        raise typer.Exit(code=1)


@trace_app.command("list")
def trace_list(
    db_path: Annotated[Path, typer.Option("--db")] = Path(".rsi-data/traces.sqlite3"),
    limit: Annotated[int, typer.Option("--limit")] = 20,
) -> None:
    store = TraceStore(db_path)
    runs = store.list_eval_runs(limit=limit)
    console.print(json.dumps(runs, indent=2, ensure_ascii=False))


@trace_app.command("failures")
def trace_failures(
    eval_run_id: Annotated[str, typer.Argument(...)],
    db_path: Annotated[Path, typer.Option("--db")] = Path(".rsi-data/traces.sqlite3"),
) -> None:
    store = TraceStore(db_path)
    console.print(json.dumps(store.summarize_failures(eval_run_id), indent=2, ensure_ascii=False))


@trace_app.command("diagnose")
def trace_diagnose(
    eval_run_id: Annotated[str, typer.Argument(...)],
    suite_path: Annotated[Path | None, typer.Option("--suite", exists=True)] = None,
    db_path: Annotated[Path, typer.Option("--db")] = Path(".rsi-data/traces.sqlite3"),
) -> None:
    store = TraceStore(db_path)
    suite = load_suite(suite_path)[0] if suite_path else None
    report = diagnose_eval_run(store, eval_run_id, suite=suite)
    console.print(json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False))


@trace_app.command("show")
def trace_show(
    task_run_id: Annotated[str, typer.Argument(...)],
    db_path: Annotated[Path, typer.Option("--db")] = Path(".rsi-data/traces.sqlite3"),
    include_items: Annotated[bool, typer.Option("--items")] = False,
) -> None:
    store = TraceStore(db_path)
    data = store.get_task_trace(task_run_id)
    if not data:
        console.print(f"[red]Task run '{task_run_id}' not found.[/red]")
        raise typer.Exit(code=1)
    out = {
        "trace": data["trace"].model_dump(mode="json"),
        "events_count": len(data["events"]),
    }
    if include_items:
        out["effective_items"] = data["effective_items"]
    console.print(json.dumps(out, indent=2, ensure_ascii=False))


@parallel_app.command("status")
def parallel_status(
    socket: Annotated[Path | None, typer.Option("--socket")] = None,
) -> None:
    resp = asyncio.run(ParallelSupervisorClient(socket or _default_socket()).status())
    console.print(json.dumps(resp, indent=2, ensure_ascii=False))


@parallel_app.command("list")
def parallel_list(
    socket: Annotated[Path | None, typer.Option("--socket")] = None,
) -> None:
    resp = asyncio.run(ParallelSupervisorClient(socket or _default_socket()).list_profiles())
    console.print(json.dumps(resp, indent=2, ensure_ascii=False))


@parallel_app.command("start")
def parallel_start(
    profile: Annotated[str, typer.Argument(...)],
    socket: Annotated[Path | None, typer.Option("--socket")] = None,
) -> None:
    resp = asyncio.run(ParallelSupervisorClient(socket or _default_socket()).start(profile))
    console.print(json.dumps(resp, indent=2, ensure_ascii=False))
    if not resp.get("ok"):
        raise typer.Exit(code=1)


@parallel_app.command("stop")
def parallel_stop(
    profile: Annotated[str, typer.Argument(...)],
    socket: Annotated[Path | None, typer.Option("--socket")] = None,
) -> None:
    resp = asyncio.run(ParallelSupervisorClient(socket or _default_socket()).stop(profile))
    console.print(json.dumps(resp, indent=2, ensure_ascii=False))
    if not resp.get("ok"):
        raise typer.Exit(code=1)


@webhook_app.command("serve")
def webhook_serve(
    routes_path: Annotated[Path | None, typer.Option("--routes", exists=True)] = None,
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port")] = 8787,
    uds: Annotated[Path | None, typer.Option("--uds")] = None,
) -> None:
    routes = load_webhook_routes(routes_path) if routes_path else WebhookRouteConfig()
    registry = WebhookRouteRegistry(routes, routes_path=routes_path)
    asgi_app = create_webhook_app(registry)
    if uds is not None:
        uvicorn.run(asgi_app, uds=str(uds.expanduser()))
    else:
        uvicorn.run(asgi_app, host=host, port=port)


@improve_app.command("run")
def improve_run(
    suite_path: Annotated[
        Path, typer.Option("--suite", exists=True, help="Benchmark suite TOML/JSON")
    ],
    bundle_path: Annotated[
        Path, typer.Option("--bundle", exists=True, help="Starting baseline HarnessBundle TOML/JSON")
    ],
    server: Annotated[str | None, typer.Option("--server")] = None,
    auth_token: Annotated[str | None, typer.Option("--auth-token")] = None,
    db_path: Annotated[Path, typer.Option("--db")] = Path(".rsi-data/traces.sqlite3"),
    work_root: Annotated[
        Path | None, typer.Option("--work-root", help="Workspace root for pinned tasks")
    ] = None,
    out_bundle: Annotated[
        Path | None, typer.Option("--out-bundle", help="Write best promoted bundle to TOML/JSON")
    ] = None,
    iterations: Annotated[int, typer.Option("--iterations")] = 2,
    candidates_per_iter: Annotated[int, typer.Option("--candidates-per-iter")] = 2,
    concurrency: Annotated[int, typer.Option("--concurrency")] = 4,
    proposer: Annotated[ProposerKind, typer.Option("--proposer")] = ProposerKind.HYBRID,
    improver_model: Annotated[str, typer.Option("--improver-model")] = "gemini-4-hydrogen",
    candidate_model: Annotated[list[str] | None, typer.Option("--candidate-model")] = None,
    toleration: Annotated[list[str] | None, typer.Option("--toleration")] = None,
    improver_toleration: Annotated[list[str] | None, typer.Option("--improver-toleration")] = None,
    allow_level2: Annotated[bool, typer.Option("--allow-level2/--no-level2")] = True,
    probe_first: Annotated[bool, typer.Option("--probe-first/--no-probe-first")] = True,
    compose: Annotated[bool, typer.Option("--compose/--no-compose")] = True,
    baseline_run: Annotated[str | None, typer.Option("--baseline-run")] = None,
    webhook_admin_url: Annotated[str | None, typer.Option("--webhook-admin-url")] = None,
    max_holdout_drop: Annotated[float, typer.Option("--max-holdout-drop")] = 0.0,
) -> None:
    resolved_server = server or _default_server()
    resolved_token = auth_token if auth_token is not None else _default_token()
    suite, suite_dir = load_suite(suite_path)
    bundle = load_bundle(bundle_path)
    store = TraceStore(db_path)

    cfg = ImproverConfig(
        iterations=iterations,
        candidates_per_iter=candidates_per_iter,
        concurrency=concurrency,
        proposer=proposer,
        improver_model=improver_model,
        candidate_models=candidate_model or [],
        allow_level2=allow_level2,
        probe_first=probe_first,
        enable_compose=compose,
        work_root=work_root,
        extra_tolerations=[Toleration.parse(t) for t in (toleration or [])],
        improver_tolerations=[Toleration.parse(t) for t in (improver_toleration or [])],
        webhook_admin_url=webhook_admin_url,
        gate_policy=GatePolicy(max_holdout_drop=max_holdout_drop),
        out_bundle_path=out_bundle,
    )

    async def _go() -> None:
        async with RagentsApiClient(resolved_server, auth_token=resolved_token) as client:
            outcome = await run_improvement_campaign(
                client,
                store,
                suite,
                bundle,
                suite_dir=suite_dir,
                config=cfg,
                baseline_eval_run_id=baseline_run,
            )

        table = Table(
            title=f"RSI Campaign {outcome.campaign.campaign_id} ({outcome.campaign.suite_id})"
        )
        table.add_column("Iter")
        table.add_column("Label")
        table.add_column("Level")
        table.add_column("Probe")
        table.add_column("EvalRun")
        table.add_column("Dev Pass")
        table.add_column("Holdout")
        table.add_column("Tokens", justify="right")
        table.add_column("Promoted")
        for rec in outcome.iterations:
            dev_s = f"{rec.summary.dev.passed}/{rec.summary.dev.total}" if rec.summary else "-"
            ho_s = (
                f"{rec.summary.holdout.passed}/{rec.summary.holdout.total}"
                if rec.summary and rec.summary.holdout.total
                else "-"
            )
            tok_s = str(rec.summary.total_tokens) if rec.summary else "-"
            probe_s = "-" if rec.probe_passed is None else ("pass" if rec.probe_passed else "skip")
            prom_s = "[green]YES[/green]" if rec.promoted else "[dim]no[/dim]"
            table.add_row(
                str(rec.iteration),
                rec.mutation_label,
                rec.target_level,
                probe_s,
                rec.eval_run_id or "-",
                dev_s,
                ho_s,
                tok_s,
                prom_s,
            )
        console.print(table)
        console.print(
            f"Baseline: {outcome.baseline.harness_id} (dev={outcome.baseline.dev_pass_rate:.1%}, "
            f"tokens={outcome.baseline.total_tokens})\n"
            f"Best:     {outcome.best.harness_id} (dev={outcome.best.dev_pass_rate:.1%}, "
            f"holdout={outcome.best.holdout_pass_rate if outcome.best.holdout_pass_rate is not None else 'n/a'}, "
            f"tokens={outcome.best.total_tokens})"
        )
        if out_bundle:
            console.print(f"Saved best bundle -> {out_bundle}")

    asyncio.run(_go())


@campaign_app.command("list")
def campaign_list(
    db_path: Annotated[Path, typer.Option("--db")] = Path(".rsi-data/traces.sqlite3"),
    limit: Annotated[int, typer.Option("--limit")] = 20,
) -> None:
    store = TraceStore(db_path)
    items = [c.model_dump(mode="json") for c in store.list_campaigns(limit=limit)]
    console.print(json.dumps(items, indent=2, ensure_ascii=False))


@campaign_app.command("show")
def campaign_show(
    campaign_id: Annotated[str, typer.Argument(...)],
    db_path: Annotated[Path, typer.Option("--db")] = Path(".rsi-data/traces.sqlite3"),
) -> None:
    store = TraceStore(db_path)
    data = store.get_campaign(campaign_id)
    if not data:
        console.print(f"[red]Campaign '{campaign_id}' not found.[/red]")
        raise typer.Exit(code=1)
    out = {
        "campaign": data["campaign"].model_dump(mode="json"),
        "iterations": [it.model_dump(mode="json") for it in data["iterations"]],
    }
    console.print(json.dumps(out, indent=2, ensure_ascii=False))


def main() -> None:
    app()


if __name__ == "__main__":
    main()
