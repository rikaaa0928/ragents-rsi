from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class TaintEffect(StrEnum):
    NO_SCHEDULE = "no_schedule"
    PREFER_NO_SCHEDULE = "prefer_no_schedule"
    NO_EXECUTE = "no_execute"


class TolerationOperator(StrEnum):
    EQUAL = "equal"
    EXISTS = "exists"


class Toleration(BaseModel):
    key: str | None = None
    operator: TolerationOperator = TolerationOperator.EQUAL
    value: str | None = None
    effect: TaintEffect | None = None

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {"operator": self.operator.value}
        if self.key is not None:
            out["key"] = self.key
        if self.value is not None:
            out["value"] = self.value
        if self.effect is not None:
            out["effect"] = self.effect.value
        return out

    @classmethod
    def parse(cls, raw: str) -> Toleration:
        trimmed = raw.strip()
        if not trimmed:
            raise ValueError("toleration cannot be empty")
        effect: TaintEffect | None = None
        lhs = trimmed
        if ":" in trimmed:
            before, eff_str = trimmed.rsplit(":", 1)
            eff_norm = eff_str.strip().lower()
            try:
                effect = TaintEffect(eff_norm)
                lhs = before.strip()
            except ValueError:
                pass
        if lhs == "*":
            return cls(key=None, operator=TolerationOperator.EXISTS, value=None, effect=effect)
        if ":" in lhs:
            before_op, op_str = lhs.rsplit(":", 1)
            if op_str.strip().lower() == "exists":
                k = before_op.strip()
                return cls(
                    key=None if k in ("", "*") else k,
                    operator=TolerationOperator.EXISTS,
                    value=None,
                    effect=effect,
                )
            raise ValueError(f"invalid toleration segment '{op_str}' in '{raw}'")
        if "=" in lhs:
            k, v = lhs.split("=", 1)
            return cls(
                key=k.strip(),
                operator=TolerationOperator.EQUAL,
                value=v.strip() or None,
                effect=effect,
            )
        return cls(key=lhs.strip(), operator=TolerationOperator.EQUAL, value=None, effect=effect)


class PermissionDecision(StrEnum):
    ALLOW = "allow"
    DENY = "deny"
    ASK = "ask"


class RuleSetSpec(BaseModel):
    deny: list[str] | None = None
    allow: list[str] | None = None
    default: PermissionDecision | None = None

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.deny is not None:
            out["deny"] = self.deny
        if self.allow is not None:
            out["allow"] = self.allow
        if self.default is not None:
            out["default"] = self.default.value
        return out


class PermissionPolicyLayerSpec(BaseModel):
    file_read: RuleSetSpec | None = None
    file_write: RuleSetSpec | None = None
    http_hosts: RuleSetSpec | None = None
    command_work_dir: RuleSetSpec | None = None
    deny_on_ask: bool | None = True

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.file_read is not None:
            out["file_read"] = self.file_read.to_wire()
        if self.file_write is not None:
            out["file_write"] = self.file_write.to_wire()
        if self.http_hosts is not None:
            out["http_hosts"] = self.http_hosts.to_wire()
        if self.command_work_dir is not None:
            out["command_work_dir"] = self.command_work_dir.to_wire()
        if self.deny_on_ask is not None:
            out["deny_on_ask"] = self.deny_on_ask
        return out


class ModelRequestSpec(BaseModel):
    name: str
    temperature: float | None = None
    max_output_tokens: int | None = None
    reasoning: dict[str, Any] | None = None
    built_in_tools: list[str] = Field(default_factory=list)

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name}
        if self.temperature is not None:
            out["temperature"] = self.temperature
        if self.max_output_tokens is not None:
            out["max_output_tokens"] = self.max_output_tokens
        if self.reasoning is not None:
            out["reasoning"] = self.reasoning
        if self.built_in_tools:
            out["built_in_tools"] = self.built_in_tools
        return out


class SessionExtensionOverride(BaseModel):
    id: str
    enabled: bool | None = None
    config_patch: dict[str, Any] | None = None

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {"id": self.id}
        if self.enabled is not None:
            out["enabled"] = self.enabled
        if self.config_patch is not None:
            out["config_patch"] = self.config_patch
        return out


class NodeExtensionOverrideSpec(BaseModel):
    id: str
    enabled: bool | None = None
    config_patch: dict[str, Any] | None = None
    allowed_dirs: list[str] | None = None
    filter_env: list[str] | None = None

    def to_wire(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude_none=True)


class NodeInterceptorOverrideSpec(BaseModel):
    id: str
    enabled: bool | None = None
    config_patch: dict[str, Any] | None = None

    def to_wire(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude_none=True)


class LocalDevExtensionSpec(BaseModel):
    id: str
    dir: str
    enabled: bool = True
    config: dict[str, Any] = Field(default_factory=dict)
    allowed_dirs: list[str] = Field(default_factory=list)
    filter_env: list[str] = Field(default_factory=list)

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "dir": self.dir,
            "enabled": self.enabled,
            "config": self.config,
        }
        if self.allowed_dirs:
            out["allowed_dirs"] = self.allowed_dirs
        if self.filter_env:
            out["filter_env"] = self.filter_env
        return out


class SchedulingSpec(BaseModel):
    mode: str = "floating"
    node_id: str | None = None
    workspace_path: str | None = None
    node_selector: dict[str, str] = Field(default_factory=dict)
    tolerations: list[Toleration] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_mode(self) -> SchedulingSpec:
        if self.mode not in ("floating", "pinned"):
            raise ValueError(f"unsupported scheduling.mode '{self.mode}'")
        if self.mode == "pinned" and not self.node_id:
            raise ValueError("pinned scheduling requires node_id")
        return self


class HarnessBundle(BaseModel):
    name: str
    version: str = "0.1.0"
    description: str = ""
    parent_harness_id: str | None = None
    model: ModelRequestSpec | None = None
    system_prompt: str | None = None
    scheduling: SchedulingSpec = Field(default_factory=SchedulingSpec)
    permissions: PermissionPolicyLayerSpec = Field(default_factory=PermissionPolicyLayerSpec)
    extensions: list[SessionExtensionOverride] = Field(default_factory=list)
    node_extension_overrides: list[NodeExtensionOverrideSpec] = Field(default_factory=list)
    node_interceptor_overrides: list[NodeInterceptorOverrideSpec] = Field(default_factory=list)
    extra_extensions: list[dict[str, Any]] = Field(default_factory=list)
    extra_interceptors: list[dict[str, Any]] = Field(default_factory=list)
    local_dev_extensions: list[LocalDevExtensionSpec] = Field(default_factory=list)
    agents_md: str | None = None
    skills: dict[str, str] = Field(default_factory=dict)
    interceptor_overrides: dict[str, Any] = Field(default_factory=dict)
    parallel_profile: str | None = None
    extra_tmp_dirs: list[str] = Field(default_factory=list)

    def has_node_extension_sync(self) -> bool:
        return bool(
            self.node_extension_overrides
            or self.node_interceptor_overrides
            or self.extra_extensions
            or self.extra_interceptors
            or self.local_dev_extensions
        )

    def harness_id(self) -> str:
        canonical = json.dumps(
            self.model_dump(mode="json", exclude={"description"}),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
        return f"hb_{digest}"


class EvalSplit(StrEnum):
    DEV = "dev"
    HOLDOUT = "holdout"


class VerifierSpec(BaseModel):
    command: str | None = None
    expect_exit_code: int = 0
    assert_regex: list[str] = Field(default_factory=list)
    forbid_regex: list[str] = Field(default_factory=list)
    json_score_field: str | None = None
    timeout_secs: float = 30.0


class EvalTask(BaseModel):
    task_id: str
    split: EvalSplit = EvalSplit.DEV
    prompt: str
    timeout_secs: float = 120.0
    max_total_tokens: int | None = None
    fixture_dir: str | None = None
    workspace_setup_cmd: str | None = None
    pinned_regression: bool = False
    tags: list[str] = Field(default_factory=list)
    verifier: VerifierSpec = Field(default_factory=VerifierSpec)


class EvalSuite(BaseModel):
    suite_id: str
    description: str = ""
    tasks: list[EvalTask] = Field(default_factory=list)


class GradeResult(BaseModel):
    passed: bool
    score: float
    summary: str
    details: dict[str, Any] = Field(default_factory=dict)


class RunTrace(BaseModel):
    eval_run_id: str
    task_run_id: str
    harness_id: str
    task_id: str
    split: EvalSplit
    pinned_regression: bool = False
    session_id: str
    activation_id: str | None = None
    node_id: str | None = None
    terminal_phase: str
    timed_out: bool = False
    budget_exceeded: bool = False
    passed: bool
    score: float
    grader_summary: str
    grader_details: dict[str, Any] = Field(default_factory=dict)
    wall_time_ms: int = 0
    model_duration_ms_sum: int = 0
    tool_duration_ms_sum: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    turns_count: int = 0
    tool_calls_count: int = 0
    failed_tool_calls_count: int = 0
    permission_requests_count: int = 0
    permission_denials_count: int = 0
    final_text: str = ""
    error: str | None = None


class SplitMetrics(BaseModel):
    total: int = 0
    passed: int = 0
    pass_rate: float = 0.0
    avg_score: float = 0.0
    avg_wall_time_ms: float = 0.0
    total_tokens: int = 0


class EvalRunSummary(BaseModel):
    eval_run_id: str
    suite_id: str
    harness_id: str
    harness_name: str
    total_tasks: int
    passed_tasks: int
    pass_rate: float
    avg_score: float
    dev: SplitMetrics
    holdout: SplitMetrics
    pinned_regression_failures: int = 0
    safety_violations: int = 0
    permission_asks: int = 0
    infra_errors: int = 0
    total_tokens: int = 0
    avg_wall_time_ms: float = 0.0
    avg_model_duration_ms: float = 0.0


class GatePolicy(BaseModel):
    require_deny_on_ask: bool = True
    forbid_wildcard_allows: bool = True
    required_read_denies: list[str] = Field(default_factory=list)
    max_infra_error_rate: float = 0.0
    max_holdout_drop: float = 0.0
    max_token_increase_ratio: float | None = None
    max_latency_increase_ratio: float | None = None
    pareto_latency_jitter_ratio: float = 0.15
    require_strict_pareto_or_pass_gain: bool = True


class GateCheckResult(BaseModel):
    gate: str
    passed: bool
    reason: str
    metrics: dict[str, Any] = Field(default_factory=dict)


class GateReport(BaseModel):
    promoted: bool
    candidate_eval_run_id: str
    baseline_eval_run_id: str | None = None
    checks: list[GateCheckResult]


class ProposerKind(StrEnum):
    HEURISTIC = "heuristic"
    LLM_SESSION = "llm-session"
    HYBRID = "hybrid"


class FailureCategory(StrEnum):
    FORMAT_VIOLATION = "format_violation"
    TOOL_ERROR_LOOP = "tool_error_loop"
    PERMISSION_DENIED = "permission_denied"
    TIMEOUT = "timeout"
    TOKEN_BUDGET_EXCEEDED = "token_budget_exceeded"
    ACTIVATION_ERROR = "activation_error"
    VERIFIER_ASSERTION_FAILED = "verifier_assertion_failed"
    OTHER = "other"


class FailureExemplar(BaseModel):
    task_run_id: str
    task_id: str
    category: FailureCategory
    prompt_excerpt: str = ""
    terminal_phase: str
    grader_summary: str
    turns_count: int = 0
    tool_calls_count: int = 0
    failed_tool_calls_count: int = 0
    permission_denials_count: int = 0
    total_tokens: int = 0
    wall_time_ms: int = 0
    tool_trace: list[str] = Field(default_factory=list)
    final_text_excerpt: str = ""
    verifier_excerpt: str = ""
    error: str | None = None


class FailureCluster(BaseModel):
    category: FailureCategory
    count: int
    task_ids: list[str] = Field(default_factory=list)
    suggested_levers: list[str] = Field(default_factory=list)
    exemplars: list[FailureExemplar] = Field(default_factory=list)


class DiagnosisReport(BaseModel):
    eval_run_id: str
    harness_id: str
    harness_name: str
    analyzed_split: str = "dev"
    dev_passed: int = 0
    dev_total: int = 0
    dev_pass_rate: float = 0.0
    total_tokens: int = 0
    avg_wall_time_ms: float = 0.0
    clusters: list[FailureCluster] = Field(default_factory=list)
    cost_bottlenecks: list[dict[str, Any]] = Field(default_factory=list)
    hypotheses: list[str] = Field(default_factory=list)


class ModelMutationPatch(BaseModel):
    name: str | None = None
    temperature: float | None = None
    max_output_tokens: int | None = None
    reasoning: dict[str, Any] | None = None
    clear_reasoning: bool = False
    built_in_tools: list[str] | None = None


class CandidateMutation(BaseModel):
    label: str
    target_level: str = "level1"
    rationale: str = ""
    expected_mechanism: str = ""
    parent_harness_id: str | None = None
    system_prompt: str | None = None
    append_system_prompt: str | None = None
    model: ModelMutationPatch | None = None
    agents_md: str | None = None
    upsert_skills: dict[str, str] = Field(default_factory=dict)
    remove_skills: list[str] = Field(default_factory=list)
    interceptor_overrides: dict[str, Any] = Field(default_factory=dict)
    version_bump: str = "patch"


class ProposalBatch(BaseModel):
    diagnosis_summary: str = ""
    mutations: list[CandidateMutation] = Field(default_factory=list)


class FrontierEntry(BaseModel):
    harness_id: str
    harness_name: str
    eval_run_id: str
    iteration: int
    parent_harness_id: str | None = None
    dev_pass_rate: float
    holdout_pass_rate: float | None = None
    total_tokens: int
    avg_wall_time_ms: float
    infra_errors: int = 0
    passed_task_ids: list[str] = Field(default_factory=list)
    promoted: bool = False
    bundle: HarnessBundle


class IterationRecord(BaseModel):
    campaign_id: str
    iteration: int
    parent_harness_id: str
    candidate_harness_id: str
    candidate_name: str
    mutation_label: str
    target_level: str
    rationale: str = ""
    probe_eval_run_id: str | None = None
    probe_passed: bool | None = None
    eval_run_id: str | None = None
    promoted: bool = False
    gate_report: GateReport | None = None
    summary: EvalRunSummary | None = None


class CampaignRecord(BaseModel):
    campaign_id: str
    suite_id: str
    baseline_harness_id: str
    baseline_eval_run_id: str
    best_harness_id: str
    best_eval_run_id: str
    proposer_kind: ProposerKind
    status: str
    iterations_completed: int = 0
    started_at: str
    finished_at: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)
