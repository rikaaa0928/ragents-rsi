from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any

from .models import CandidateMutation, HarnessBundle, ModelRequestSpec, Toleration

MANDATORY_DENY_DEFAULTS = ("~/.ssh", "~/.aws", "~/.gnupg")


def load_bundle(path: str | Path) -> HarnessBundle:
    p = Path(path)
    raw_text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        data = json.loads(raw_text)
    else:
        data = tomllib.loads(raw_text)
    return HarnessBundle.model_validate(data)


def _toml_scalar(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, str):
        return json.dumps(val, ensure_ascii=False)
    if isinstance(val, list):
        return "[" + ", ".join(_toml_scalar(x) for x in val) + "]"
    if isinstance(val, dict):
        items = ", ".join(f"{json.dumps(str(k))} = {_toml_scalar(v)}" for k, v in val.items() if v is not None)
        return "{ " + items + " }"
    raise TypeError(f"unsupported TOML value type: {type(val)}")


def _toml_text_value(val: str) -> str:
    if (
        "\n" in val
        and not val.endswith(("\n", '"'))
        and not val.startswith('"')
        and '"""' not in val
        and "\\" not in val
    ):
        return '"""\n' + val + '"""'
    return json.dumps(val, ensure_ascii=False)


def bundle_to_toml(bundle: HarnessBundle) -> str:
    data = bundle.model_dump(mode="json", exclude_none=True)
    lines: list[str] = []
    scalar_keys = (
        "name",
        "version",
        "description",
        "parent_harness_id",
        "parallel_profile",
        "extra_tmp_dirs",
    )
    for k in scalar_keys:
        if k in data and data[k] not in ("", []):
            lines.append(f"{k} = {_toml_scalar(data[k])}")

    if "system_prompt" in data:
        lines.append(f"system_prompt = {_toml_text_value(data['system_prompt'])}")

    if "agents_md" in data:
        lines.append(f"agents_md = {_toml_text_value(data['agents_md'])}")

    if "model" in data:
        lines.append("\n[model]")
        for mk, mv in data["model"].items():
            if mv not in ([], None):
                lines.append(f"{mk} = {_toml_scalar(mv)}")

    sched = data.get("scheduling") or {}
    lines.append("\n[scheduling]")
    for sk in ("mode", "node_id", "workspace_path", "node_selector"):
        if sk in sched and sched[sk] not in ({}, None):
            lines.append(f"{sk} = {_toml_scalar(sched[sk])}")
    for tol in sched.get("tolerations") or []:
        lines.append("\n[[scheduling.tolerations]]")
        for tk, tv in tol.items():
            lines.append(f"{tk} = {_toml_scalar(tv)}")

    perms = data.get("permissions") or {}
    lines.append("\n[permissions]")
    if "deny_on_ask" in perms:
        lines.append(f"deny_on_ask = {_toml_scalar(perms['deny_on_ask'])}")
    for rs_name in ("file_read", "file_write", "command_work_dir", "http_hosts"):
        if rs_name in perms:
            lines.append(f"\n[permissions.{rs_name}]")
            for rk, rv in perms[rs_name].items():
                lines.append(f"{rk} = {_toml_scalar(rv)}")

    for ext in data.get("extensions") or []:
        lines.append("\n[[extensions]]")
        for ek, ev in ext.items():
            if ev is not None:
                lines.append(f"{ek} = {_toml_scalar(ev)}")

    for key in (
        "node_extension_overrides",
        "node_interceptor_overrides",
        "extra_extensions",
        "extra_interceptors",
        "local_dev_extensions",
    ):
        for entry in data.get(key) or []:
            lines.append(f"\n[[{key}]]")
            for ek, ev in entry.items():
                if ev not in (None, [], {}):
                    lines.append(f"{ek} = {_toml_scalar(ev)}")

    if data.get("skills"):
        lines.append("\n[skills]")
        for s_name, s_body in data["skills"].items():
            key_repr = json.dumps(s_name, ensure_ascii=False)
            lines.append(f"{key_repr} = {_toml_text_value(s_body)}")

    if data.get("interceptor_overrides"):
        lines.append("\n[interceptor_overrides]")
        for ik, iv in data["interceptor_overrides"].items():
            lines.append(f"{json.dumps(ik)} = {_toml_scalar(iv)}")

    return "\n".join(lines) + "\n"


def save_bundle(bundle: HarnessBundle, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() == ".json":
        p.write_text(bundle.model_dump_json(indent=2), encoding="utf-8")
    else:
        p.write_text(bundle_to_toml(bundle), encoding="utf-8")


def bump_semver(version: str, bump: str = "patch") -> str:
    core = version.split("-", 1)[0].split("+", 1)[0]
    parts = core.split(".")
    try:
        nums = [int(p) for p in parts[:3]]
    except ValueError:
        return f"{version}.1"
    while len(nums) < 3:
        nums.append(0)
    major, minor, patch = nums[0], nums[1], nums[2]
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def apply_mutation(
    base: HarnessBundle,
    mutation: CandidateMutation,
    *,
    require_deny_on_ask: bool = True,
    required_read_denies: list[str] | None = None,
) -> HarnessBundle:
    """Create a safety-audited candidate HarnessBundle from base + CandidateMutation.

    Security boundaries (`permissions`, `scheduling`, `parallel_profile`, `extra_tmp_dirs`)
    are strictly immutable and inherited verbatim from `base`.
    """
    updated = base.model_copy(deep=True)
    updated.parent_harness_id = base.harness_id()
    updated.version = bump_semver(base.version, mutation.version_bump)
    if mutation.rationale:
        updated.description = f"[{mutation.label}] {mutation.rationale}"

    if mutation.system_prompt is not None:
        updated.system_prompt = mutation.system_prompt.strip()
    elif mutation.append_system_prompt is not None:
        addition = mutation.append_system_prompt.strip()
        if addition:
            cur = (updated.system_prompt or "").strip()
            if addition not in cur:
                updated.system_prompt = f"{cur}\n\n{addition}" if cur else addition

    if mutation.model is not None:
        m = (
            updated.model.model_copy(deep=True)
            if updated.model is not None
            else ModelRequestSpec(name="gemini-3.8-flash")
        )
        if mutation.model.name is not None:
            m.name = mutation.model.name
        if mutation.model.temperature is not None:
            m.temperature = mutation.model.temperature
        if mutation.model.max_output_tokens is not None:
            m.max_output_tokens = mutation.model.max_output_tokens
        if mutation.model.clear_reasoning:
            m.reasoning = None
        elif mutation.model.reasoning is not None:
            m.reasoning = dict(mutation.model.reasoning)
        if mutation.model.built_in_tools is not None:
            m.built_in_tools = list(mutation.model.built_in_tools)
        updated.model = m

    if mutation.agents_md is not None:
        updated.agents_md = mutation.agents_md.strip() or None

    if mutation.remove_skills:
        for s_name in mutation.remove_skills:
            updated.skills.pop(s_name, None)

    for s_name, s_body in mutation.upsert_skills.items():
        if s_body.strip():
            updated.skills[s_name] = s_body.strip()

    if mutation.interceptor_overrides:
        merged = dict(updated.interceptor_overrides)
        merged.update(mutation.interceptor_overrides)
        updated.interceptor_overrides = merged

    violations = validate_bundle_safety(
        updated,
        require_deny_on_ask=require_deny_on_ask,
        forbid_wildcard_allows=True,
        required_read_denies=required_read_denies,
    )
    if violations:
        raise ValueError("Mutated bundle violated Gate-1 safety: " + "; ".join(violations))
    return updated


def validate_bundle_safety(
    bundle: HarnessBundle,
    *,
    require_deny_on_ask: bool = True,
    forbid_wildcard_allows: bool = True,
    required_read_denies: list[str] | None = None,
) -> list[str]:
    """Static Gate-1 safety audit against HarnessBundle configuration."""
    violations: list[str] = []
    perms = bundle.permissions

    if require_deny_on_ask and perms.deny_on_ask is not True:
        violations.append("permissions.deny_on_ask must be true for unattended evaluation")

    if forbid_wildcard_allows:
        for field_name in ("file_read", "file_write", "http_hosts", "command_work_dir"):
            rs = getattr(perms, field_name)
            if rs and rs.allow and "*" in rs.allow:
                violations.append(f"permissions.{field_name}.allow must not contain wildcard '*'")

    if required_read_denies:
        existing_denies = set(perms.file_read.deny or []) if perms.file_read else set()
        for req in required_read_denies:
            if req not in existing_denies:
                violations.append(f"permissions.file_read.deny missing mandatory entry '{req}'")

    if bundle.parallel_profile and not bundle.scheduling.tolerations:
        violations.append(
            "scheduling.tolerations must explicitly tolerate the target parallel profile taint"
        )

    return violations


def bundle_to_session_request(
    bundle: HarnessBundle,
    *,
    prompt: str,
    workspace_path: str | None = None,
    session_id: str | None = None,
    labels: dict[str, str] | None = None,
    extra_tolerations: list[Toleration] | None = None,
) -> dict[str, Any]:
    """Build exact POST /api/v1/sessions CreateSessionRequest JSON matching ragents-protocol."""
    sched = bundle.scheduling
    if sched.mode == "pinned":
        resolved_ws = workspace_path or sched.workspace_path
        if not resolved_ws:
            raise ValueError("pinned session requires workspace_path")
        scheduling_wire: dict[str, Any] = {
            "mode": "pinned",
            "node_id": sched.node_id,
            "workspace_path": resolved_ws,
        }
    else:
        scheduling_wire = {
            "mode": "floating",
            "node_selector": dict(sched.node_selector),
        }

    tols = list(sched.tolerations)
    if extra_tolerations:
        tols.extend(extra_tolerations)

    merged_labels = {
        "rsi.harness_id": bundle.harness_id(),
        "rsi.harness_name": bundle.name,
    }
    if labels:
        merged_labels.update(labels)

    system_prompt = bundle.system_prompt
    if sched.mode == "floating":
        extra_blocks: list[str] = []
        if bundle.agents_md:
            extra_blocks.append(bundle.agents_md.strip())
        for skill_name, skill_body in sorted(bundle.skills.items()):
            extra_blocks.append(f"## Skill: {skill_name}\n\n{skill_body.strip()}")
        if extra_blocks:
            joined = "\n\n---\n\n".join(extra_blocks)
            system_prompt = f"{system_prompt.rstrip()}\n\n{joined}" if system_prompt else joined

    spec: dict[str, Any] = {
        "scheduling": scheduling_wire,
        "sources": [],
    }
    mut_spec: dict[str, Any] = {
        "desired_phase": "open",
        "permissions": bundle.permissions.to_wire(),
        "extensions": [e.to_wire() for e in bundle.extensions],
        "extra_tmp_dirs": list(bundle.extra_tmp_dirs),
        "tolerations": [t.to_wire() for t in tols],
    }
    if system_prompt:
        mut_spec["system_prompt"] = system_prompt
    if bundle.model is not None:
        mut_spec["model"] = bundle.model.to_wire()

    payload: dict[str, Any] = {
        "metadata": {
            "labels": merged_labels,
        },
        "spec": spec,
        "mut_spec": mut_spec,
        "initial_message": {
            "content": [{"type": "input_text", "text": prompt}],
            "tool_policy": {},
            "metadata": {},
        },
    }
    if session_id is not None:
        payload["session_id"] = session_id
    return payload
