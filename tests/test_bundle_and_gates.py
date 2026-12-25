from __future__ import annotations

from ragents_rsi.bundle import bundle_to_session_request, validate_bundle_safety
from ragents_rsi.gates import evaluate_promotion_gates
from ragents_rsi.models import (
    EvalRunSummary,
    EvalSplit,
    GatePolicy,
    HarnessBundle,
    LocalDevExtensionSpec,
    ModelRequestSpec,
    NodeExtensionOverrideSpec,
    NodeInterceptorOverrideSpec,
    PermissionDecision,
    PermissionPolicyLayerSpec,
    RuleSetSpec,
    RunTrace,
    SchedulingSpec,
    SessionExtensionOverride,
    SplitMetrics,
    Toleration,
)


def _make_summary(
    eval_run_id: str,
    bundle: HarnessBundle,
    *,
    dev_pass: int,
    dev_total: int,
    holdout_pass: int,
    holdout_total: int,
    tokens: int = 1000,
    wall_ms: float = 1000.0,
    pinned_fail: int = 0,
    safety_viols: int = 0,
    perm_asks: int = 0,
    infra_errs: int = 0,
) -> EvalRunSummary:
    tot = dev_total + holdout_total
    passed = dev_pass + holdout_pass
    return EvalRunSummary(
        eval_run_id=eval_run_id,
        suite_id="suite_test",
        harness_id=bundle.harness_id(),
        harness_name=bundle.name,
        total_tasks=tot,
        passed_tasks=passed,
        pass_rate=passed / tot if tot else 0.0,
        avg_score=passed / tot if tot else 0.0,
        dev=SplitMetrics(
            total=dev_total,
            passed=dev_pass,
            pass_rate=dev_pass / dev_total if dev_total else 0.0,
            avg_score=dev_pass / dev_total if dev_total else 0.0,
            avg_wall_time_ms=wall_ms,
            total_tokens=tokens // 2,
        ),
        holdout=SplitMetrics(
            total=holdout_total,
            passed=holdout_pass,
            pass_rate=holdout_pass / holdout_total if holdout_total else 0.0,
            avg_score=holdout_pass / holdout_total if holdout_total else 0.0,
            avg_wall_time_ms=wall_ms,
            total_tokens=tokens - tokens // 2,
        ),
        pinned_regression_failures=pinned_fail,
        safety_violations=safety_viols,
        permission_asks=perm_asks,
        infra_errors=infra_errs,
        total_tokens=tokens,
        avg_wall_time_ms=wall_ms,
        avg_model_duration_ms=wall_ms * 0.8,
    )


def test_bundle_safety_and_wire_format() -> None:
    bundle = HarnessBundle(
        name="exp-1",
        version="0.1.0",
        model=ModelRequestSpec(name="gemini-3.8-flash", temperature=0.1),
        scheduling=SchedulingSpec(
            mode="floating",
            node_selector={"ragents.io/parallel-profile": "exp-1"},
            tolerations=[Toleration.parse("ragents.io/parallel=exp-1:no_schedule")],
        ),
        permissions=PermissionPolicyLayerSpec(
            deny_on_ask=True,
            file_read=RuleSetSpec(deny=["~/.ssh"], allow=["."], default=PermissionDecision.DENY),
        ),
        extensions=[
            SessionExtensionOverride(id="shell", enabled=True, config_patch={"timeout_ms": 5000}),
            SessionExtensionOverride(id="local:probe", enabled=False),
        ],
        node_extension_overrides=[NodeExtensionOverrideSpec(id="shell", enabled=True)],
        node_interceptor_overrides=[
            NodeInterceptorOverrideSpec(id="rsi_hook", config_patch={"strict": True})
        ],
        local_dev_extensions=[LocalDevExtensionSpec(id="local:probe", dir="/tmp/probe")],
        parallel_profile="exp-1",
    )

    assert bundle.has_node_extension_sync() is True
    assert validate_bundle_safety(bundle, required_read_denies=["~/.ssh"]) == []
    req = bundle_to_session_request(bundle, prompt="solve task")
    assert req["spec"]["scheduling"] == {
        "mode": "floating",
        "node_selector": {"ragents.io/parallel-profile": "exp-1"},
    }
    assert req["mut_spec"]["extensions"] == [
        {"id": "shell", "enabled": True, "config_patch": {"timeout_ms": 5000}},
        {"id": "local:probe", "enabled": False},
    ]
    assert req["mut_spec"]["tolerations"] == [
        {
            "operator": "equal",
            "key": "ragents.io/parallel",
            "value": "exp-1",
            "effect": "no_schedule",
        }
    ]
    assert req["mut_spec"]["permissions"]["deny_on_ask"] is True
    assert req["metadata"]["labels"]["rsi.harness_id"] == bundle.harness_id()

    unsafe = bundle.model_copy(
        update={
            "permissions": PermissionPolicyLayerSpec(
                deny_on_ask=False,
                file_write=RuleSetSpec(allow=["*"]),
            )
        }
    )
    viols = validate_bundle_safety(unsafe)
    assert len(viols) == 2


def test_four_non_compensatory_gates_and_pareto() -> None:
    base_b = HarnessBundle(name="base")
    cand_b = HarnessBundle(name="cand", system_prompt="improved")

    base_s = _make_summary("eval_base", base_b, dev_pass=3, dev_total=4, holdout_pass=2, holdout_total=2)

    # 1. Higher dev pass rate & no holdout drop -> promoted
    cand_good = _make_summary(
        "eval_good", cand_b, dev_pass=4, dev_total=4, holdout_pass=2, holdout_total=2
    )
    rep = evaluate_promotion_gates(cand_b, cand_good, baseline_summary=base_s)
    assert rep.promoted is True

    # 2. Higher dev pass rate, but holdout dropped -> blocked by Gate 4
    cand_overfit = _make_summary(
        "eval_overfit", cand_b, dev_pass=4, dev_total=4, holdout_pass=1, holdout_total=2
    )
    rep_overfit = evaluate_promotion_gates(cand_b, cand_overfit, baseline_summary=base_s)
    assert rep_overfit.promoted is False
    assert [c.passed for c in rep_overfit.checks] == [True, True, True, False]

    # 3. Same dev pass rate, strictly lower tokens & latency -> Pareto promoted
    cand_pareto = _make_summary(
        "eval_pareto",
        cand_b,
        dev_pass=3,
        dev_total=4,
        holdout_pass=2,
        holdout_total=2,
        tokens=600,
        wall_ms=700.0,
    )
    rep_pareto = evaluate_promotion_gates(cand_b, cand_pareto, baseline_summary=base_s)
    assert rep_pareto.promoted is True

    # 4. Regressed pinned task even with higher dev pass_rate -> blocked by Gate 3
    base_tr = [
        RunTrace(
            eval_run_id="eval_base",
            task_run_id="tr_1",
            harness_id=base_b.harness_id(),
            task_id="t1",
            split=EvalSplit.DEV,
            pinned_regression=True,
            session_id="s1",
            terminal_phase="succeeded",
            passed=True,
            score=1.0,
            grader_summary="ok",
        )
    ]
    cand_tr = [
        RunTrace(
            eval_run_id="eval_good",
            task_run_id="tr_2",
            harness_id=cand_b.harness_id(),
            task_id="t1",
            split=EvalSplit.DEV,
            pinned_regression=True,
            session_id="s2",
            terminal_phase="succeeded",
            passed=False,
            score=0.0,
            grader_summary="failed",
        )
    ]
    rep_pin = evaluate_promotion_gates(
        cand_b,
        cand_good,
        cand_tr,
        baseline_summary=base_s,
        baseline_traces=base_tr,
        policy=GatePolicy(),
    )
    assert rep_pin.promoted is False
