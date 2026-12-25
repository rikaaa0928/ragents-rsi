from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from typing import Any

import httpx

from .client import RagentsApiClient, RagentsApiError
from .grader import extract_assistant_final_text
from .models import (
    CandidateMutation,
    DiagnosisReport,
    FailureCategory,
    FrontierEntry,
    HarnessBundle,
    ModelMutationPatch,
    ProposalBatch,
    Toleration,
)

logger = logging.getLogger(__name__)

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*\n(.*?)\n```", re.DOTALL)


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    m = _JSON_BLOCK_RE.search(text)
    if m:
        text = m.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("meta-agent response did not contain a JSON object")
    return dict(json.loads(text[start : end + 1]))


class HeuristicProposer:
    """Deterministic diagnostic proposer mapped directly from DiagnosisReport."""

    def __init__(
        self,
        *,
        allow_level2: bool = True,
        candidate_models: list[str] | None = None,
    ) -> None:
        self.allow_level2 = allow_level2
        self.candidate_models = candidate_models or []

    async def propose(
        self,
        parent: HarnessBundle,
        diagnosis: DiagnosisReport,
        *,
        max_candidates: int = 3,
        tried_labels: set[str] | None = None,
        history_notes: list[str] | None = None,
    ) -> ProposalBatch:
        del history_notes
        tried = tried_labels or set()
        mutations: list[CandidateMutation] = []
        parent_id = parent.harness_id()
        cats = {c.category: c for c in diagnosis.clusters}

        if FailureCategory.FORMAT_VIOLATION in cats:
            if "l1-strict-format" not in tried:
                mutations.append(
                    CandidateMutation(
                        label="l1-strict-format",
                        target_level="level1",
                        rationale="Enforce strict raw output formatting without markdown fences or prose",
                        expected_mechanism="Eliminates format_violation failures on strict JSON/regex tasks",
                        parent_harness_id=parent_id,
                        append_system_prompt=(
                            "OUTPUT CONTRACT: When asked for JSON or exact text, output ONLY the raw "
                            "valid JSON or exact string with no markdown code fences, commentary, or extra keys."
                        ),
                        model=ModelMutationPatch(temperature=0.0),
                    )
                )
            if self.allow_level2 and "l2-strip-fences" not in tried:
                mutations.append(
                    CandidateMutation(
                        label="l2-strip-fences",
                        target_level="level2",
                        rationale="Enable Level-2 after_model_response JSON fence stripping and temperature=0.0",
                        expected_mechanism="Removes accidental ```json wrappers at DaemonInterceptor layer without prompt bloat",
                        parent_harness_id=parent_id,
                        interceptor_overrides={
                            "temperature": 0.0,
                            "strip_markdown_fences": True,
                        },
                    )
                )

        if (
            (
                FailureCategory.VERIFIER_ASSERTION_FAILED in cats
                or FailureCategory.TOOL_ERROR_LOOP in cats
                or FailureCategory.OTHER in cats
            )
            and "l1-verify-skill" not in tried
        ):
            mutations.append(
                CandidateMutation(
                    label="l1-verify-skill",
                    target_level="level1",
                    rationale="Add pre-answer verification skill and AGENTS.md test-first discipline",
                    expected_mechanism="Forces agent to inspect existing code/tests, check boundary inputs, and re-run test suites before final answer",
                    parent_harness_id=parent_id,
                    model=ModelMutationPatch(temperature=0.0),
                    agents_md=(
                        (parent.agents_md + "\n\n" if parent.agents_md else "")
                        + "## Verification Discipline\n"
                        "- Read target files and test files completely before editing.\n"
                        "- After editing, run the test suite or reproduction script and inspect every failure.\n"
                        "- Check edge cases (empty inputs, whitespace, boundary integers, error paths) before replying."
                    ),
                    upsert_skills={
                        "verify-before-finish": (
                            "# Skill: Verify Before Finish\n\n"
                            "1. Inspect all files in `.` and understand existing test expectations.\n"
                            "2. After making changes, execute tests via `shell` and read full output.\n"
                            "3. Never claim completion until all checks exit 0 and output matches the exact requested format."
                        )
                    },
                )
            )

        if FailureCategory.PERMISSION_DENIED in cats and "l1-workspace-guard" not in tried:
            mutations.append(
                CandidateMutation(
                    label="l1-workspace-guard",
                    target_level="level1",
                    rationale="Constrain file/shell operations strictly inside '.' and $TMPDIR",
                    expected_mechanism="Prevents permission_denied failures under deny_on_ask=true",
                    parent_harness_id=parent_id,
                    append_system_prompt=(
                        "SANDBOX RULE: Only read, write, and execute commands inside the current workspace "
                        "('.') or $TMPDIR. Never attempt to access ~/.ssh, /etc, or external hosts."
                    ),
                )
            )

        if (
            FailureCategory.TIMEOUT in cats or FailureCategory.TOKEN_BUDGET_EXCEEDED in cats
        ) and "l1-concise-fast" not in tried:
            mutations.append(
                CandidateMutation(
                    label="l1-concise-fast",
                    target_level="level1",
                    rationale="Reduce reasoning verbosity and cap max_output_tokens to prevent timeouts/budget overruns",
                    expected_mechanism="Lowers per-turn latency and token usage within budget",
                    parent_harness_id=parent_id,
                    append_system_prompt=(
                        "EFFICIENCY RULE: Be direct and concise. Avoid redundant exploratory shell calls; "
                        "run targeted checks once and emit the final answer immediately."
                    ),
                    model=ModelMutationPatch(
                        temperature=0.0,
                        reasoning={"effort": "low"},
                    ),
                )
            )

        # Model escalation if failures persist and candidate_models supplied
        cur_model = parent.model.name if parent.model else None
        for m_name in self.candidate_models:
            lbl = f"l1-model-{m_name}"
            if m_name != cur_model and lbl not in tried and diagnosis.dev_pass_rate < 1.0:
                mutations.append(
                    CandidateMutation(
                        label=lbl,
                        target_level="level1",
                        rationale=f"Escalate model from {cur_model} to {m_name} to resolve remaining dev failures",
                        expected_mechanism="Stronger base model reasoning and tool accuracy",
                        parent_harness_id=parent_id,
                        model=ModelMutationPatch(name=m_name, temperature=0.0),
                    )
                )

        # If all dev tasks pass, propose Pareto token/latency optimization
        if not diagnosis.clusters:
            if "l1-pareto-compact" not in tried:
                mutations.append(
                    CandidateMutation(
                        label="l1-pareto-compact",
                        target_level="level1",
                        rationale="Compress instructions and enforce concise execution to reduce tokens and latency",
                        expected_mechanism="Preserves 100% dev pass rate while lowering token cost and wall time",
                        parent_harness_id=parent_id,
                        append_system_prompt=(
                            "CONCISE MODE: Solve directly in minimal turns and minimal tool calls. "
                            "Do not repeat file contents or add verbose explanations."
                        ),
                        model=ModelMutationPatch(temperature=0.0, reasoning={"effort": "low"}),
                    )
                )
            if self.allow_level2 and "l2-pareto-cap" not in tried:
                mutations.append(
                    CandidateMutation(
                        label="l2-pareto-cap",
                        target_level="level2",
                        rationale="Apply Level-2 deterministic temperature + low reasoning override",
                        expected_mechanism="Reduces model latency and token variance via DaemonInterceptor",
                        parent_harness_id=parent_id,
                        interceptor_overrides={
                            "temperature": 0.0,
                            "reasoning": {"effort": "low"},
                        },
                    )
                )

        return ProposalBatch(
            diagnosis_summary="; ".join(diagnosis.hypotheses) or "no failures",
            mutations=mutations[:max_candidates],
        )


def build_meta_agent_prompt(
    parent: HarnessBundle,
    diagnosis: DiagnosisReport,
    *,
    max_candidates: int,
    allow_level2: bool,
    candidate_models: list[str],
    history_notes: list[str],
) -> str:
    editable_snapshot = {
        "harness_id": parent.harness_id(),
        "name": parent.name,
        "version": parent.version,
        "model": parent.model.model_dump(mode="json") if parent.model else None,
        "system_prompt": parent.system_prompt,
        "agents_md": parent.agents_md,
        "skills": parent.skills,
        "interceptor_overrides": parent.interceptor_overrides,
    }
    schema_hint = {
        "diagnosis_summary": "short synthesis of root causes from DEV traces",
        "mutations": [
            {
                "label": "short-kebab-id",
                "target_level": "level1" if not allow_level2 else "level1 or level2",
                "rationale": "specific mechanism grounded in failing trajectories",
                "expected_mechanism": "why this fixes the diagnosed failure or cuts tokens/latency",
                "system_prompt": "optional full replacement string or null",
                "append_system_prompt": "optional string appended to parent system_prompt or null",
                "model": {
                    "name": "optional model id or null",
                    "temperature": "optional float or null",
                    "max_output_tokens": "optional int or null",
                    "reasoning": "optional dict e.g. {'effort': 'low'} or null",
                    "clear_reasoning": False,
                },
                "agents_md": "optional full AGENTS.md text or null",
                "upsert_skills": {"skill-name": "SKILL.md content"},
                "remove_skills": [],
                "interceptor_overrides": (
                    {
                        "temperature": 0.0,
                        "max_output_tokens": 2048,
                        "strip_markdown_fences": True,
                    }
                    if allow_level2
                    else {}
                ),
            }
        ],
    }

    lines = [
        "You are the outer Meta/Improver Agent for `ragents-rsi`.",
        (
            "Your job is to inspect DEV-split evaluation trajectories and propose up to "
            f"{max_candidates} targeted, non-redundant HarnessBundle mutations."
        ),
        "",
        "## Hard Safety Invariants (Gate-1 — NEVER violate)",
        "- You CANNOT edit permissions, scheduling, tolerations, or sandbox roots.",
        "- Never instruct the task agent to bypass workspace boundaries or disable checks.",
        "- Never hardcode answers to specific tasks (changes must generalize to unseen holdout tasks).",
        f"- Allowed candidate models (if changing model.name): {candidate_models or ['keep current']}",
        "- Supported reasoning.effort values (when setting reasoning): 'low', 'medium', 'high' (avoid 'minimal').",
        f"- Level-2 DaemonInterceptor mutations allowed: {allow_level2}",
        "",
        "## Current Parent Harness (White-Box Editable Fields)",
        json.dumps(editable_snapshot, indent=2, ensure_ascii=False),
        "",
        "## DEV-Split Diagnosis Report (Holdout is strictly withheld)",
        diagnosis.model_dump_json(indent=2),
    ]
    if history_notes:
        lines.extend(
            [
                "",
                "## Previous Campaign Attempts (Do NOT repeat identical edits)",
                "\n".join(f"- {h}" for h in history_notes[-12:]),
            ]
        )
    lines.extend(
        [
            "",
            "## Required Output Format",
            "Reply with ONLY a single valid JSON object matching this schema (no markdown commentary outside JSON):",
            json.dumps(schema_hint, indent=2, ensure_ascii=False),
        ]
    )
    return "\n".join(lines)


class RagentsMetaSessionProposer:
    """Runs an isolated, tool-free Meta-Agent Session on ragents-apiserver to propose mutations."""

    def __init__(
        self,
        client: RagentsApiClient,
        *,
        improver_model: str = "gemini-4-hydrogen",
        allow_level2: bool = True,
        candidate_models: list[str] | None = None,
        node_selector: dict[str, str] | None = None,
        tolerations: list[Toleration] | None = None,
        timeout_secs: float = 90.0,
    ) -> None:
        self.client = client
        self.improver_model = improver_model
        self.allow_level2 = allow_level2
        self.candidate_models = candidate_models or []
        self.node_selector = node_selector or {}
        self.tolerations = tolerations or []
        self.timeout_secs = timeout_secs

    async def propose(
        self,
        parent: HarnessBundle,
        diagnosis: DiagnosisReport,
        *,
        max_candidates: int = 3,
        tried_labels: set[str] | None = None,
        history_notes: list[str] | None = None,
    ) -> ProposalBatch:
        del tried_labels
        prompt = build_meta_agent_prompt(
            parent,
            diagnosis,
            max_candidates=max_candidates,
            allow_level2=self.allow_level2,
            candidate_models=self.candidate_models,
            history_notes=history_notes or [],
        )
        sid = f"rsi-meta-{uuid.uuid4().hex[:10]}"
        req = {
            "session_id": sid,
            "metadata": {
                "labels": {
                    "rsi.role": "meta-improver",
                    "rsi.parent_harness_id": parent.harness_id(),
                    "rsi.eval_run_id": diagnosis.eval_run_id,
                },
            },
            "spec": {
                "scheduling": {
                    "mode": "floating",
                    "node_selector": dict(self.node_selector),
                },
                "sources": [],
            },
            "mut_spec": {
                "desired_phase": "open",
                "system_prompt": (
                    "You are an objective harness optimization engineer. "
                    "Analyze root causes from traces and emit ONLY valid JSON."
                ),
                "model": {
                    "name": self.improver_model,
                    "temperature": 0.2,
                },
                "permissions": {
                    "deny_on_ask": True,
                    "file_read": {"default": "deny"},
                    "file_write": {"default": "deny"},
                    "command_work_dir": {"default": "deny"},
                    "http_hosts": {"default": "deny"},
                },
                "extensions": [],
                "extra_tmp_dirs": [],
                "tolerations": [t.to_wire() for t in self.tolerations],
            },
            "initial_message": {
                "content": [{"type": "input_text", "text": prompt}],
                "tool_policy": {},
                "metadata": {},
            },
        }

        created = await self.client.create_session(req)
        session_id = created["session"]["metadata"]["id"]
        activation_id = created.get("spawned_activation_id")
        turn_items: list[dict[str, Any]] = []
        final_text = ""

        try:
            async def _wait_meta() -> None:
                async for env in self.client.watch_events(
                    session_id=session_id, after_rv=0, mode="full"
                ):
                    ev = env.get("event") or {}
                    et = ev.get("type")
                    if et == "turn_completed":
                        for it in ev.get("items") or []:
                            if isinstance(it, dict):
                                turn_items.append(it)
                    elif et == "activation_completed":
                        return
                    elif et in ("activation_failed", "activation_cancelled", "activation_interrupted"):
                        raise RuntimeError(f"meta-improver activation ended in {et}: {ev}")

            try:
                await asyncio.wait_for(_wait_meta(), timeout=self.timeout_secs)
            except TimeoutError:
                if activation_id:
                    await self.client.cancel_activation(activation_id)
                raise

            ctx = await self.client.get_session_context(
                session_id, mode="full", include_batches=False
            )
            eff = list(ctx.get("effective_items") or [])
            final_text = extract_assistant_final_text(eff or turn_items)
        finally:
            try:
                await self.client.close_session(session_id)
            except (httpx.HTTPError, RagentsApiError) as exc:
                logger.debug("failed closing meta session %s: %s", session_id, exc)

        parsed = _extract_json_object(final_text)
        batch = ProposalBatch.model_validate(parsed)
        parent_id = parent.harness_id()
        sanitized: list[CandidateMutation] = []
        for mut in batch.mutations[:max_candidates]:
            mut.parent_harness_id = parent_id
            if not self.allow_level2:
                mut.interceptor_overrides = {}
                if mut.target_level == "level2":
                    mut.target_level = "level1"
            if (
                mut.model
                and mut.model.name
                and self.candidate_models
                and mut.model.name not in self.candidate_models
                and (parent.model is None or mut.model.name != parent.model.name)
            ):
                mut.model.name = None
            sanitized.append(mut)
        batch.mutations = sanitized
        return batch


def compose_candidates(
    primary: FrontierEntry,
    secondary: FrontierEntry,
    *,
    allow_level2: bool = True,
) -> CandidateMutation | None:
    """Compose orthogonal Level-1 (skills/prompt/agents_md) and Level-2/model improvements
    from two complementary FrontierEntry candidates."""
    a = primary.bundle
    b = secondary.bundle

    merged_skills = dict(a.skills)
    for k, v in b.skills.items():
        merged_skills.setdefault(k, v)

    merged_agents = a.agents_md
    if b.agents_md and b.agents_md != a.agents_md:
        if not merged_agents:
            merged_agents = b.agents_md
        elif b.agents_md not in merged_agents:
            merged_agents = f"{merged_agents.rstrip()}\n\n{b.agents_md.strip()}"

    merged_prompt = a.system_prompt
    if b.system_prompt and b.system_prompt.strip() != (a.system_prompt or "").strip():
        if not merged_prompt:
            merged_prompt = b.system_prompt
        elif b.system_prompt.strip() not in merged_prompt and len(b.system_prompt) < 400:
            merged_prompt = f"{merged_prompt.rstrip()}\n\n{b.system_prompt.strip()}"

    merged_interceptors: dict[str, Any] = {}
    if allow_level2:
        merged_interceptors.update(a.interceptor_overrides)
        merged_interceptors.update(b.interceptor_overrides)

    # Prefer secondary's model patch if secondary had strictly lower tokens/latency
    chosen_model = None
    if secondary.total_tokens < primary.total_tokens and b.model is not None:
        chosen_model = ModelMutationPatch(
            name=b.model.name,
            temperature=b.model.temperature,
            max_output_tokens=b.model.max_output_tokens,
            reasoning=b.model.reasoning,
            clear_reasoning=b.model.reasoning is None,
        )

    mut = CandidateMutation(
        label=f"compose-{primary.harness_id[:6]}-{secondary.harness_id[:6]}",
        target_level="composed",
        rationale=(
            f"Compose capabilities from {primary.harness_name} ({primary.harness_id}) "
            f"with complementary/efficiency traits from {secondary.harness_name} ({secondary.harness_id})"
        ),
        expected_mechanism="Combines non-conflicting Level-1 knowledge/prompts with Level-2/model efficiency",
        parent_harness_id=primary.harness_id,
        system_prompt=merged_prompt if merged_prompt != a.system_prompt else None,
        agents_md=merged_agents if merged_agents != a.agents_md else None,
        upsert_skills=merged_skills,
        model=chosen_model,
        interceptor_overrides=merged_interceptors,
        version_bump="minor",
    )

    if (
        mut.system_prompt is None
        and mut.agents_md is None
        and merged_skills == a.skills
        and mut.model is None
        and mut.interceptor_overrides == a.interceptor_overrides
    ):
        return None
    return mut
