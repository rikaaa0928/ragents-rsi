from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any

from .models import HarnessBundle, Toleration

MANDATORY_DENY_DEFAULTS = ("~/.ssh", "~/.aws", "~/.gnupg")


def load_bundle(path: str | Path) -> HarnessBundle:
    p = Path(path)
    raw_text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        data = json.loads(raw_text)
    else:
        data = tomllib.loads(raw_text)
    return HarnessBundle.model_validate(data)


def save_bundle(bundle: HarnessBundle, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(bundle.model_dump_json(indent=2), encoding="utf-8")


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
        "desired_phase": "open",
        "permissions": bundle.permissions.to_wire(),
        "extensions": [e.to_wire() for e in bundle.extensions],
        "extra_tmp_dirs": list(bundle.extra_tmp_dirs),
        "tolerations": [t.to_wire() for t in tols],
    }
    if system_prompt:
        spec["system_prompt"] = system_prompt
    if bundle.model is not None:
        spec["model"] = bundle.model.to_wire()

    payload: dict[str, Any] = {
        "labels": merged_labels,
        "spec": spec,
        "initial_message": {
            "content": [{"type": "input_text", "text": prompt}],
            "tool_policy": {},
            "metadata": {},
        },
    }
    if session_id is not None:
        payload["session_id"] = session_id
    return payload
