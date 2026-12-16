from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .models import (
    CampaignRecord,
    EvalRunSummary,
    EvalSplit,
    GateReport,
    HarnessBundle,
    IterationRecord,
    ProposerKind,
    RunTrace,
)


class TraceStore:
    """SQLite WAL archive for HarnessBundles, EvalRuns, TaskRuns, and raw traces."""

    def __init__(self, db_path: str | Path = ".rsi-data/traces.sqlite3") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS bundles (
                    harness_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    version TEXT NOT NULL,
                    bundle_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS eval_runs (
                    eval_run_id TEXT PRIMARY KEY,
                    suite_id TEXT NOT NULL,
                    harness_id TEXT NOT NULL REFERENCES bundles(harness_id),
                    status TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    summary_json TEXT,
                    gate_report_json TEXT
                );

                CREATE TABLE IF NOT EXISTS task_runs (
                    task_run_id TEXT PRIMARY KEY,
                    eval_run_id TEXT NOT NULL REFERENCES eval_runs(eval_run_id),
                    task_id TEXT NOT NULL,
                    split TEXT NOT NULL,
                    passed INTEGER NOT NULL,
                    score REAL NOT NULL,
                    terminal_phase TEXT NOT NULL,
                    wall_time_ms INTEGER NOT NULL,
                    total_tokens INTEGER NOT NULL,
                    trace_json TEXT NOT NULL,
                    events_json TEXT NOT NULL,
                    items_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_task_runs_eval_run
                    ON task_runs(eval_run_id, passed, split);

                CREATE TABLE IF NOT EXISTS campaigns (
                    campaign_id TEXT PRIMARY KEY,
                    suite_id TEXT NOT NULL,
                    baseline_harness_id TEXT NOT NULL,
                    baseline_eval_run_id TEXT NOT NULL,
                    best_harness_id TEXT NOT NULL,
                    best_eval_run_id TEXT NOT NULL,
                    proposer_kind TEXT NOT NULL,
                    status TEXT NOT NULL,
                    iterations_completed INTEGER NOT NULL DEFAULT 0,
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    config_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS campaign_iterations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    campaign_id TEXT NOT NULL REFERENCES campaigns(campaign_id),
                    iteration INTEGER NOT NULL,
                    parent_harness_id TEXT NOT NULL,
                    candidate_harness_id TEXT NOT NULL,
                    candidate_name TEXT NOT NULL,
                    mutation_label TEXT NOT NULL,
                    target_level TEXT NOT NULL,
                    rationale TEXT NOT NULL,
                    probe_eval_run_id TEXT,
                    probe_passed INTEGER,
                    eval_run_id TEXT,
                    promoted INTEGER NOT NULL DEFAULT 0,
                    record_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_campaign_iters
                    ON campaign_iterations(campaign_id, iteration);
                """
            )

    def record_bundle(self, bundle: HarnessBundle) -> str:
        hid = bundle.harness_id()
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO bundles (harness_id, name, version, bundle_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (hid, bundle.name, bundle.version, bundle.model_dump_json(), now),
            )
        return hid

    def create_eval_run(self, eval_run_id: str, suite_id: str, bundle: HarnessBundle) -> None:
        hid = self.record_bundle(bundle)
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO eval_runs (eval_run_id, suite_id, harness_id, status, started_at)
                VALUES (?, ?, ?, 'running', ?)
                """,
                (eval_run_id, suite_id, hid, now),
            )

    def finish_eval_run(
        self,
        eval_run_id: str,
        summary: EvalRunSummary,
        gate_report: GateReport | None = None,
    ) -> None:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE eval_runs
                SET status = 'completed',
                    finished_at = ?,
                    summary_json = ?,
                    gate_report_json = ?
                WHERE eval_run_id = ?
                """,
                (
                    now,
                    summary.model_dump_json(),
                    gate_report.model_dump_json() if gate_report else None,
                    eval_run_id,
                ),
            )

    def record_task_run(
        self,
        trace: RunTrace,
        events: list[dict[str, Any]],
        effective_items: list[dict[str, Any]],
    ) -> None:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO task_runs (
                    task_run_id, eval_run_id, task_id, split, passed, score,
                    terminal_phase, wall_time_ms, total_tokens,
                    trace_json, events_json, items_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace.task_run_id,
                    trace.eval_run_id,
                    trace.task_id,
                    trace.split.value,
                    1 if trace.passed else 0,
                    trace.score,
                    trace.terminal_phase,
                    trace.wall_time_ms,
                    trace.total_tokens,
                    trace.model_dump_json(),
                    json.dumps(events, ensure_ascii=False),
                    json.dumps(effective_items, ensure_ascii=False),
                    now,
                ),
            )

    def list_eval_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT r.eval_run_id, r.suite_id, r.harness_id, b.name AS harness_name,
                       r.status, r.started_at, r.finished_at, r.summary_json, r.gate_report_json
                FROM eval_runs r
                JOIN bundles b ON r.harness_id = b.harness_id
                ORDER BY r.started_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        out = []
        for row in rows:
            item = dict(row)
            if item["summary_json"]:
                item["summary"] = json.loads(item.pop("summary_json"))
            else:
                item.pop("summary_json")
                item["summary"] = None
            if item["gate_report_json"]:
                item["gate_report"] = json.loads(item.pop("gate_report_json"))
            else:
                item.pop("gate_report_json")
                item["gate_report"] = None
            out.append(item)
        return out

    def get_eval_run(self, eval_run_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT r.*, b.name AS harness_name, b.bundle_json
                FROM eval_runs r
                JOIN bundles b ON r.harness_id = b.harness_id
                WHERE r.eval_run_id = ?
                """,
                (eval_run_id,),
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["bundle"] = HarnessBundle.model_validate_json(d.pop("bundle_json"))
        d["summary"] = (
            EvalRunSummary.model_validate_json(d.pop("summary_json"))
            if d["summary_json"]
            else None
        )
        d["gate_report"] = (
            GateReport.model_validate_json(d.pop("gate_report_json"))
            if d["gate_report_json"]
            else None
        )
        return d

    def list_task_runs(
        self,
        eval_run_id: str,
        *,
        only_failed: bool = False,
        split: EvalSplit | None = None,
    ) -> list[RunTrace]:
        sql = "SELECT trace_json FROM task_runs WHERE eval_run_id = ?"
        params: list[Any] = [eval_run_id]
        if only_failed:
            sql += " AND passed = 0"
        if split is not None:
            sql += " AND split = ?"
            params.append(split.value)
        sql += " ORDER BY created_at ASC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [RunTrace.model_validate_json(r["trace_json"]) for r in rows]

    def list_task_traces_with_details(
        self,
        eval_run_id: str,
        *,
        only_failed: bool = False,
        split: EvalSplit | None = None,
    ) -> list[dict[str, Any]]:
        sql = "SELECT trace_json, events_json, items_json FROM task_runs WHERE eval_run_id = ?"
        params: list[Any] = [eval_run_id]
        if only_failed:
            sql += " AND passed = 0"
        if split is not None:
            sql += " AND split = ?"
            params.append(split.value)
        sql += " ORDER BY created_at ASC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            {
                "trace": RunTrace.model_validate_json(r["trace_json"]),
                "events": json.loads(r["events_json"]),
                "effective_items": json.loads(r["items_json"]),
            }
            for r in rows
        ]

    def get_bundle(self, harness_id: str) -> HarnessBundle | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT bundle_json FROM bundles WHERE harness_id = ?",
                (harness_id,),
            ).fetchone()
        if not row:
            return None
        return HarnessBundle.model_validate_json(row["bundle_json"])

    def create_campaign(self, campaign: CampaignRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO campaigns (
                    campaign_id, suite_id, baseline_harness_id, baseline_eval_run_id,
                    best_harness_id, best_eval_run_id, proposer_kind, status,
                    iterations_completed, started_at, finished_at, config_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    campaign.campaign_id,
                    campaign.suite_id,
                    campaign.baseline_harness_id,
                    campaign.baseline_eval_run_id,
                    campaign.best_harness_id,
                    campaign.best_eval_run_id,
                    campaign.proposer_kind.value,
                    campaign.status,
                    campaign.iterations_completed,
                    campaign.started_at,
                    campaign.finished_at,
                    json.dumps(campaign.config, ensure_ascii=False),
                ),
            )

    def record_iteration(self, rec: IterationRecord) -> None:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO campaign_iterations (
                    campaign_id, iteration, parent_harness_id, candidate_harness_id,
                    candidate_name, mutation_label, target_level, rationale,
                    probe_eval_run_id, probe_passed, eval_run_id, promoted,
                    record_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.campaign_id,
                    rec.iteration,
                    rec.parent_harness_id,
                    rec.candidate_harness_id,
                    rec.candidate_name,
                    rec.mutation_label,
                    rec.target_level,
                    rec.rationale,
                    rec.probe_eval_run_id,
                    None if rec.probe_passed is None else (1 if rec.probe_passed else 0),
                    rec.eval_run_id,
                    1 if rec.promoted else 0,
                    rec.model_dump_json(),
                    now,
                ),
            )

    def update_campaign(
        self,
        campaign_id: str,
        *,
        best_harness_id: str,
        best_eval_run_id: str,
        iterations_completed: int,
        status: str,
        finished_at: str | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE campaigns
                SET best_harness_id = ?,
                    best_eval_run_id = ?,
                    iterations_completed = ?,
                    status = ?,
                    finished_at = COALESCE(?, finished_at)
                WHERE campaign_id = ?
                """,
                (
                    best_harness_id,
                    best_eval_run_id,
                    iterations_completed,
                    status,
                    finished_at,
                    campaign_id,
                ),
            )

    def list_campaigns(self, limit: int = 20) -> list[CampaignRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM campaigns ORDER BY started_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            CampaignRecord(
                campaign_id=r["campaign_id"],
                suite_id=r["suite_id"],
                baseline_harness_id=r["baseline_harness_id"],
                baseline_eval_run_id=r["baseline_eval_run_id"],
                best_harness_id=r["best_harness_id"],
                best_eval_run_id=r["best_eval_run_id"],
                proposer_kind=ProposerKind(r["proposer_kind"]),
                status=r["status"],
                iterations_completed=r["iterations_completed"],
                started_at=r["started_at"],
                finished_at=r["finished_at"],
                config=json.loads(r["config_json"]),
            )
            for r in rows
        ]

    def get_campaign(self, campaign_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM campaigns WHERE campaign_id = ?",
                (campaign_id,),
            ).fetchone()
            if not row:
                return None
            iter_rows = conn.execute(
                "SELECT record_json FROM campaign_iterations WHERE campaign_id = ? ORDER BY id ASC",
                (campaign_id,),
            ).fetchall()
        camp = CampaignRecord(
            campaign_id=row["campaign_id"],
            suite_id=row["suite_id"],
            baseline_harness_id=row["baseline_harness_id"],
            baseline_eval_run_id=row["baseline_eval_run_id"],
            best_harness_id=row["best_harness_id"],
            best_eval_run_id=row["best_eval_run_id"],
            proposer_kind=ProposerKind(row["proposer_kind"]),
            status=row["status"],
            iterations_completed=row["iterations_completed"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            config=json.loads(row["config_json"]),
        )
        iters = [IterationRecord.model_validate_json(r["record_json"]) for r in iter_rows]
        return {"campaign": camp, "iterations": iters}

    def get_task_trace(self, task_run_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT trace_json, events_json, items_json FROM task_runs WHERE task_run_id = ?",
                (task_run_id,),
            ).fetchone()
        if not row:
            return None
        return {
            "trace": RunTrace.model_validate_json(row["trace_json"]),
            "events": json.loads(row["events_json"]),
            "effective_items": json.loads(row["items_json"]),
        }

    def summarize_failures(self, eval_run_id: str) -> dict[str, Any]:
        failed = self.list_task_runs(eval_run_id, only_failed=True)
        clusters: dict[str, list[dict[str, Any]]] = {}
        for tr in failed:
            if tr.timed_out:
                bucket = "timeout"
            elif tr.budget_exceeded:
                bucket = "token_budget_exceeded"
            elif tr.permission_denials_count > 0:
                bucket = "permission_denied"
            elif tr.terminal_phase != "succeeded":
                bucket = f"activation_{tr.terminal_phase}"
            else:
                bucket = f"verifier:{tr.grader_summary.split(':', 1)[0][:60]}"
            clusters.setdefault(bucket, []).append(
                {
                    "task_run_id": tr.task_run_id,
                    "task_id": tr.task_id,
                    "split": tr.split.value,
                    "summary": tr.grader_summary,
                    "turns": tr.turns_count,
                    "total_tokens": tr.total_tokens,
                    "wall_time_ms": tr.wall_time_ms,
                }
            )
        return {
            "eval_run_id": eval_run_id,
            "failed_count": len(failed),
            "clusters": clusters,
        }
