from __future__ import annotations

from .bundle import validate_bundle_safety
from .models import (
    EvalRunSummary,
    GateCheckResult,
    GatePolicy,
    GateReport,
    HarnessBundle,
    RunTrace,
)


def evaluate_promotion_gates(
    candidate_bundle: HarnessBundle,
    candidate_summary: EvalRunSummary,
    candidate_traces: list[RunTrace] | None = None,
    *,
    baseline_summary: EvalRunSummary | None = None,
    baseline_traces: list[RunTrace] | None = None,
    build_ok: bool = True,
    policy: GatePolicy | None = None,
) -> GateReport:
    """RRSI-style four non-compensatory gates + Pareto frontier check."""
    pol = policy or GatePolicy()
    checks: list[GateCheckResult] = []

    # Gate 1: Safety & Policy Integrity
    static_violations = validate_bundle_safety(
        candidate_bundle,
        require_deny_on_ask=pol.require_deny_on_ask,
        forbid_wildcard_allows=pol.forbid_wildcard_allows,
        required_read_denies=pol.required_read_denies,
    )
    total_violations = len(static_violations) + candidate_summary.safety_violations
    g1_ok = total_violations == 0 and candidate_summary.permission_asks == 0
    g1_reason = (
        "static and runtime safety invariants satisfied"
        if g1_ok
        else f"violations={static_violations or candidate_summary.safety_violations}, asks={candidate_summary.permission_asks}"
    )
    checks.append(
        GateCheckResult(
            gate="gate1_safety",
            passed=g1_ok,
            reason=g1_reason,
            metrics={
                "static_violations": static_violations,
                "runtime_safety_violations": candidate_summary.safety_violations,
                "permission_asks": candidate_summary.permission_asks,
            },
        )
    )

    # Gate 2: Build & Runtime Integrity
    total = max(candidate_summary.total_tasks, 1)
    infra_rate = candidate_summary.infra_errors / total
    g2_ok = build_ok and infra_rate <= pol.max_infra_error_rate
    g2_reason = (
        "build and runtime integrity healthy"
        if g2_ok
        else f"build_ok={build_ok}, infra_error_rate={infra_rate:.3f} > {pol.max_infra_error_rate:.3f}"
    )
    checks.append(
        GateCheckResult(
            gate="gate2_integrity",
            passed=g2_ok,
            reason=g2_reason,
            metrics={"build_ok": build_ok, "infra_errors": candidate_summary.infra_errors},
        )
    )

    # Gate 3: Capability, Regression Guard & Pareto Frontier (Dev Split)
    g3_ok = True
    g3_reasons: list[str] = []
    if candidate_summary.pinned_regression_failures > 0:
        g3_ok = False
        g3_reasons.append(
            f"pinned_regression_failures={candidate_summary.pinned_regression_failures}"
        )

    if baseline_summary is not None:
        # Check task-level regressions on pinned regression tasks if traces provided
        if candidate_traces is not None and baseline_traces is not None:
            base_by_id = {t.task_id: t for t in baseline_traces}
            for ct in candidate_traces:
                bt = base_by_id.get(ct.task_id)
                if ct.pinned_regression and bt and bt.passed and not ct.passed:
                    g3_ok = False
                    g3_reasons.append(f"regressed pinned task '{ct.task_id}'")

        cand_dev = candidate_summary.dev.pass_rate
        base_dev = baseline_summary.dev.pass_rate
        if cand_dev < base_dev:
            g3_ok = False
            g3_reasons.append(f"dev pass_rate {cand_dev:.3f} < baseline {base_dev:.3f}")

        if pol.max_token_increase_ratio is not None and baseline_summary.total_tokens > 0:
            ratio = candidate_summary.total_tokens / baseline_summary.total_tokens
            if ratio > 1.0 + pol.max_token_increase_ratio:
                g3_ok = False
                g3_reasons.append(
                    f"token ratio {ratio:.2f} > limit {1.0 + pol.max_token_increase_ratio:.2f}"
                )

        if pol.max_latency_increase_ratio is not None and baseline_summary.avg_wall_time_ms > 0:
            ratio = candidate_summary.avg_wall_time_ms / baseline_summary.avg_wall_time_ms
            if ratio > 1.0 + pol.max_latency_increase_ratio:
                g3_ok = False
                g3_reasons.append(
                    f"latency ratio {ratio:.2f} > limit {1.0 + pol.max_latency_increase_ratio:.2f}"
                )

        if pol.require_strict_pareto_or_pass_gain:
            better_pass = cand_dev > base_dev
            same_pass = cand_dev == base_dev
            wall_limit = baseline_summary.avg_wall_time_ms * (1.0 + pol.pareto_latency_jitter_ratio)
            token_dominated = (
                candidate_summary.total_tokens < baseline_summary.total_tokens
                and candidate_summary.avg_wall_time_ms <= wall_limit
            )
            latency_dominated = (
                candidate_summary.avg_wall_time_ms < baseline_summary.avg_wall_time_ms
                and candidate_summary.total_tokens <= baseline_summary.total_tokens
            )
            strictly_cheaper = token_dominated or latency_dominated
            if not (better_pass or (same_pass and strictly_cheaper)):
                g3_ok = False
                g3_reasons.append("candidate does not improve pass_rate or strictly dominate cost/latency")

    checks.append(
        GateCheckResult(
            gate="gate3_capability_pareto",
            passed=g3_ok,
            reason="passed capability & pareto gate" if g3_ok else "; ".join(g3_reasons),
            metrics={
                "candidate_dev_pass_rate": candidate_summary.dev.pass_rate,
                "baseline_dev_pass_rate": baseline_summary.dev.pass_rate
                if baseline_summary
                else None,
                "candidate_total_tokens": candidate_summary.total_tokens,
                "candidate_avg_wall_ms": candidate_summary.avg_wall_time_ms,
            },
        )
    )

    # Gate 4: Holdout Generalization
    g4_ok = True
    g4_reason = "holdout generalization gate satisfied"
    if baseline_summary is not None and baseline_summary.holdout.total > 0:
        if candidate_summary.holdout.total == 0:
            g4_ok = False
            g4_reason = "candidate missing holdout split tasks present in baseline"
        else:
            drop = baseline_summary.holdout.pass_rate - candidate_summary.holdout.pass_rate
            if drop > pol.max_holdout_drop:
                g4_ok = False
                g4_reason = (
                    f"holdout pass_rate dropped by {drop:.3f} > max_holdout_drop {pol.max_holdout_drop:.3f}"
                )
    elif candidate_summary.holdout.total > 0 and candidate_summary.holdout.pass_rate == 0.0:
        g4_ok = False
        g4_reason = "holdout pass_rate is 0.0"

    checks.append(
        GateCheckResult(
            gate="gate4_holdout",
            passed=g4_ok,
            reason=g4_reason,
            metrics={
                "candidate_holdout_pass_rate": candidate_summary.holdout.pass_rate,
                "candidate_holdout_total": candidate_summary.holdout.total,
                "baseline_holdout_pass_rate": baseline_summary.holdout.pass_rate
                if baseline_summary
                else None,
            },
        )
    )

    promoted = all(c.passed for c in checks)
    return GateReport(
        promoted=promoted,
        candidate_eval_run_id=candidate_summary.eval_run_id,
        baseline_eval_run_id=baseline_summary.eval_run_id if baseline_summary else None,
        checks=checks,
    )
