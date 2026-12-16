from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic import ValidationError

from .bundle import apply_mutation, save_bundle, validate_bundle_safety
from .client import RagentsApiClient, RagentsApiError
from .diagnoser import diagnose_eval_run
from .eval_runner import run_eval_suite
from .gates import evaluate_promotion_gates
from .models import (
    CampaignRecord,
    CandidateMutation,
    EvalRunSummary,
    EvalSplit,
    EvalSuite,
    FrontierEntry,
    GatePolicy,
    HarnessBundle,
    IterationRecord,
    ProposerKind,
    RunTrace,
    Toleration,
)
from .pareto import ParetoArchive, make_frontier_entry
from .proposer import HeuristicProposer, RagentsMetaSessionProposer, compose_candidates
from .trace_store import TraceStore

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ImproverConfig:
    iterations: int = 3
    candidates_per_iter: int = 2
    concurrency: int = 4
    proposer: ProposerKind = ProposerKind.HYBRID
    improver_model: str = "gemini-4-hydrogen"
    improver_node_selector: dict[str, str] = field(default_factory=dict)
    improver_tolerations: list[Toleration] = field(default_factory=list)
    candidate_models: list[str] = field(default_factory=list)
    allow_level2: bool = True
    probe_first: bool = True
    probe_max_tasks: int = 3
    enable_compose: bool = True
    work_root: Path | None = None
    extra_tolerations: list[Toleration] = field(default_factory=list)
    webhook_admin_url: str | None = None
    gate_policy: GatePolicy = field(default_factory=GatePolicy)
    out_bundle_path: Path | None = None


@dataclass(slots=True)
class CampaignOutcome:
    campaign: CampaignRecord
    baseline: FrontierEntry
    best: FrontierEntry
    frontier: list[FrontierEntry]
    iterations: list[IterationRecord]


def _pick_probe_task_ids(
    parent_traces: list[RunTrace],
    *,
    max_tasks: int = 3,
) -> set[str]:
    dev_traces = [t for t in parent_traces if t.split == EvalSplit.DEV]
    failing = [t.task_id for t in dev_traces if not t.passed]
    if not failing:
        return set()
    chosen: list[str] = failing[:max_tasks]
    if len(chosen) < max_tasks:
        for t in dev_traces:
            if t.pinned_regression and t.passed and t.task_id not in chosen:
                chosen.append(t.task_id)
                break
    return set(chosen)


async def _propose_mutations(
    *,
    config: ImproverConfig,
    client: RagentsApiClient,
    parent: HarnessBundle,
    diagnosis: Any,
    tried_labels: set[str],
    history_notes: list[str],
) -> list[CandidateMutation]:
    heuristic = HeuristicProposer(
        allow_level2=config.allow_level2,
        candidate_models=config.candidate_models,
    )
    if config.proposer == ProposerKind.HEURISTIC:
        batch = await heuristic.propose(
            parent,
            diagnosis,
            max_candidates=config.candidates_per_iter,
            tried_labels=tried_labels,
            history_notes=history_notes,
        )
        return batch.mutations

    meta = RagentsMetaSessionProposer(
        client,
        improver_model=config.improver_model,
        allow_level2=config.allow_level2,
        candidate_models=config.candidate_models,
        node_selector=config.improver_node_selector,
        tolerations=config.improver_tolerations,
    )
    if config.proposer == ProposerKind.LLM_SESSION:
        batch = await meta.propose(
            parent,
            diagnosis,
            max_candidates=config.candidates_per_iter,
            tried_labels=tried_labels,
            history_notes=history_notes,
        )
        return batch.mutations

    # Hybrid: try LLM Meta-Session first, then top up with Heuristic proposals on error or deficit
    mutations: list[CandidateMutation] = []
    try:
        llm_batch = await meta.propose(
            parent,
            diagnosis,
            max_candidates=config.candidates_per_iter,
            tried_labels=tried_labels,
            history_notes=history_notes,
        )
        mutations.extend(llm_batch.mutations)
    except (httpx.HTTPError, RagentsApiError, RuntimeError, TimeoutError, ValueError, ValidationError) as exc:
        logger.warning("LLM Meta-Session proposer failed (%s); falling back to HeuristicProposer", exc)

    if len(mutations) < config.candidates_per_iter:
        h_batch = await heuristic.propose(
            parent,
            diagnosis,
            max_candidates=config.candidates_per_iter - len(mutations),
            tried_labels=tried_labels | {m.label for m in mutations},
            history_notes=history_notes,
        )
        mutations.extend(h_batch.mutations)
    return mutations[: config.candidates_per_iter]


async def run_improvement_campaign(
    client: RagentsApiClient,
    store: TraceStore,
    suite: EvalSuite,
    baseline_bundle: HarnessBundle,
    *,
    suite_dir: Path,
    config: ImproverConfig,
    baseline_eval_run_id: str | None = None,
) -> CampaignOutcome:
    static_viols = validate_bundle_safety(
        baseline_bundle,
        require_deny_on_ask=config.gate_policy.require_deny_on_ask,
        forbid_wildcard_allows=config.gate_policy.forbid_wildcard_allows,
        required_read_denies=config.gate_policy.required_read_denies,
    )
    if static_viols:
        raise ValueError("Baseline bundle failed static Gate-1 checks: " + "; ".join(static_viols))

    if baseline_eval_run_id:
        existing = store.get_eval_run(baseline_eval_run_id)
        if not existing or not existing["summary"]:
            raise ValueError(f"Baseline eval_run '{baseline_eval_run_id}' not found or incomplete")
        base_summary: EvalRunSummary = existing["summary"]
        base_traces = store.list_task_runs(baseline_eval_run_id)
    else:
        base_summary, base_traces = await run_eval_suite(
            client,
            store,
            suite,
            baseline_bundle,
            suite_dir=suite_dir,
            concurrency=config.concurrency,
            work_root=config.work_root,
            extra_tolerations=config.extra_tolerations,
            webhook_admin_url=config.webhook_admin_url,
        )

    baseline_entry = make_frontier_entry(
        baseline_bundle,
        base_summary,
        base_traces,
        iteration=0,
        promoted=True,
    )
    archive = ParetoArchive()
    archive.add(baseline_entry)
    best_entry = baseline_entry
    best_traces = base_traces
    best_summary = base_summary

    campaign_id = f"camp_{uuid.uuid4().hex[:10]}"
    started_at = datetime.now(UTC).isoformat()
    campaign = CampaignRecord(
        campaign_id=campaign_id,
        suite_id=suite.suite_id,
        baseline_harness_id=baseline_bundle.harness_id(),
        baseline_eval_run_id=base_summary.eval_run_id,
        best_harness_id=best_entry.harness_id,
        best_eval_run_id=best_entry.eval_run_id,
        proposer_kind=config.proposer,
        status="running",
        iterations_completed=0,
        started_at=started_at,
        config={
            "iterations": config.iterations,
            "candidates_per_iter": config.candidates_per_iter,
            "proposer": config.proposer.value,
            "improver_model": config.improver_model,
            "allow_level2": config.allow_level2,
            "probe_first": config.probe_first,
            "enable_compose": config.enable_compose,
        },
    )
    store.create_campaign(campaign)

    tried_labels: set[str] = set()
    history_notes: list[str] = []
    iterations_log: list[IterationRecord] = []

    async def _evaluate_candidate(
        *,
        iteration: int,
        parent_entry: FrontierEntry,
        mutation: CandidateMutation,
        cand_bundle: HarnessBundle,
    ) -> IterationRecord:
        nonlocal best_entry, best_traces, best_summary

        cand_hid = cand_bundle.harness_id()
        tried_labels.add(mutation.label)

        probe_eval_id: str | None = None
        probe_passed: bool | None = None

        parent_traces = store.list_task_runs(parent_entry.eval_run_id)
        dev_total = sum(1 for t in suite.tasks if t.split == EvalSplit.DEV)
        if config.probe_first and dev_total > 1:
            probe_ids = _pick_probe_task_ids(parent_traces, max_tasks=config.probe_max_tasks)
            if probe_ids and len(probe_ids) < dev_total:
                probe_sum, probe_trs = await run_eval_suite(
                    client,
                    store,
                    suite,
                    cand_bundle,
                    suite_dir=suite_dir,
                    concurrency=config.concurrency,
                    work_root=config.work_root,
                    split_filter=EvalSplit.DEV,
                    task_ids=probe_ids,
                    extra_tolerations=config.extra_tolerations,
                    webhook_admin_url=config.webhook_admin_url,
                )
                probe_eval_id = probe_sum.eval_run_id
                parent_by_id = {t.task_id: t for t in parent_traces}
                fixed_any = any(
                    pt.passed and not (parent_by_id.get(pt.task_id) and parent_by_id[pt.task_id].passed)
                    for pt in probe_trs
                )
                regressed_pinned = any(
                    pt.pinned_regression and not pt.passed for pt in probe_trs
                )
                probe_passed = fixed_any and not regressed_pinned
                if not probe_passed:
                    history_notes.append(
                        f"iter {iteration} '{mutation.label}' ({mutation.target_level}): "
                        f"failed probe on {sorted(probe_ids)} (pass={probe_sum.passed_tasks}/{probe_sum.total_tasks})"
                    )
                    rec = IterationRecord(
                        campaign_id=campaign_id,
                        iteration=iteration,
                        parent_harness_id=parent_entry.harness_id,
                        candidate_harness_id=cand_hid,
                        candidate_name=cand_bundle.name,
                        mutation_label=mutation.label,
                        target_level=mutation.target_level,
                        rationale=mutation.rationale,
                        probe_eval_run_id=probe_eval_id,
                        probe_passed=False,
                        promoted=False,
                    )
                    store.record_iteration(rec)
                    return rec

        cand_sum, cand_trs = await run_eval_suite(
            client,
            store,
            suite,
            cand_bundle,
            suite_dir=suite_dir,
            concurrency=config.concurrency,
            work_root=config.work_root,
            extra_tolerations=config.extra_tolerations,
            webhook_admin_url=config.webhook_admin_url,
        )
        gate_rep = evaluate_promotion_gates(
            cand_bundle,
            cand_sum,
            cand_trs,
            baseline_summary=best_summary,
            baseline_traces=best_traces,
            policy=config.gate_policy,
        )
        store.finish_eval_run(cand_sum.eval_run_id, cand_sum, gate_rep)

        entry = make_frontier_entry(
            cand_bundle,
            cand_sum,
            cand_trs,
            iteration=iteration,
            promoted=gate_rep.promoted,
        )
        archive.add(entry)

        if gate_rep.promoted:
            best_entry = entry
            best_traces = cand_trs
            best_summary = cand_sum
            history_notes.append(
                f"iter {iteration} '{mutation.label}' PROMOTED: dev={cand_sum.dev.pass_rate:.1%} "
                f"holdout={cand_sum.holdout.pass_rate:.1%} tokens={cand_sum.total_tokens}"
            )
        else:
            failed_gates = [c.gate + ": " + c.reason for c in gate_rep.checks if not c.passed]
            history_notes.append(
                f"iter {iteration} '{mutation.label}' REJECTED: dev={cand_sum.dev.pass_rate:.1%} "
                f"tokens={cand_sum.total_tokens} reasons={failed_gates}"
            )

        rec = IterationRecord(
            campaign_id=campaign_id,
            iteration=iteration,
            parent_harness_id=parent_entry.harness_id,
            candidate_harness_id=cand_hid,
            candidate_name=cand_bundle.name,
            mutation_label=mutation.label,
            target_level=mutation.target_level,
            rationale=mutation.rationale,
            probe_eval_run_id=probe_eval_id,
            probe_passed=probe_passed,
            eval_run_id=cand_sum.eval_run_id,
            promoted=gate_rep.promoted,
            gate_report=gate_rep,
            summary=cand_sum,
        )
        store.record_iteration(rec)
        return rec

    for it in range(1, config.iterations + 1):
        parent_entry = archive.select_parent() or best_entry
        diagnosis = diagnose_eval_run(store, parent_entry.eval_run_id, suite=suite)
        mutations = await _propose_mutations(
            config=config,
            client=client,
            parent=parent_entry.bundle,
            diagnosis=diagnosis,
            tried_labels=tried_labels,
            history_notes=history_notes,
        )

        for mut in mutations:
            try:
                cand_bundle = apply_mutation(
                    parent_entry.bundle,
                    mut,
                    require_deny_on_ask=config.gate_policy.require_deny_on_ask,
                    required_read_denies=config.gate_policy.required_read_denies,
                )
            except ValueError as exc:
                history_notes.append(f"iter {it} '{mut.label}' unsafe/invalid: {exc}")
                continue
            if archive.contains_harness(cand_bundle.harness_id()):
                continue
            rec = await _evaluate_candidate(
                iteration=it,
                parent_entry=parent_entry,
                mutation=mut,
                cand_bundle=cand_bundle,
            )
            iterations_log.append(rec)

        if config.enable_compose:
            pair = archive.find_complementary_pair()
            if pair is not None:
                comp_mut = compose_candidates(pair[0], pair[1], allow_level2=config.allow_level2)
                if comp_mut is not None:
                    try:
                        comp_bundle = apply_mutation(
                            pair[0].bundle,
                            comp_mut,
                            require_deny_on_ask=config.gate_policy.require_deny_on_ask,
                            required_read_denies=config.gate_policy.required_read_denies,
                        )
                    except ValueError as exc:
                        logger.debug("composed candidate invalid: %s", exc)
                    else:
                        if not archive.contains_harness(comp_bundle.harness_id()):
                            rec = await _evaluate_candidate(
                                iteration=it,
                                parent_entry=pair[0],
                                mutation=comp_mut,
                                cand_bundle=comp_bundle,
                            )
                            iterations_log.append(rec)

        store.update_campaign(
            campaign_id,
            best_harness_id=best_entry.harness_id,
            best_eval_run_id=best_entry.eval_run_id,
            iterations_completed=it,
            status="running",
        )

    finished_at = datetime.now(UTC).isoformat()
    store.update_campaign(
        campaign_id,
        best_harness_id=best_entry.harness_id,
        best_eval_run_id=best_entry.eval_run_id,
        iterations_completed=config.iterations,
        status="completed",
        finished_at=finished_at,
    )
    campaign.best_harness_id = best_entry.harness_id
    campaign.best_eval_run_id = best_entry.eval_run_id
    campaign.iterations_completed = config.iterations
    campaign.status = "completed"
    campaign.finished_at = finished_at

    if config.out_bundle_path is not None:
        save_bundle(best_entry.bundle, config.out_bundle_path)

    return CampaignOutcome(
        campaign=campaign,
        baseline=baseline_entry,
        best=best_entry,
        frontier=archive.frontier(),
        iterations=iterations_log,
    )
