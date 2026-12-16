from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route


class HarnessModelOverride(BaseModel):
    temperature: float | None = None
    max_output_tokens: int | None = None
    reasoning: dict[str, Any] | None = None
    extra_body: dict[str, Any] = Field(default_factory=dict)
    override_base_url: str | None = None
    upsert_headers: dict[str, str] = Field(default_factory=dict)


class WebhookRouteConfig(BaseModel):
    """Per-harness_id overrides applied by the Level-2 DaemonInterceptor webhook."""

    default: HarnessModelOverride | None = None
    by_harness_id: dict[str, HarnessModelOverride] = Field(default_factory=dict)
    by_harness_name: dict[str, HarnessModelOverride] = Field(default_factory=dict)
    denied_hosts: list[str] = Field(default_factory=list)


def load_webhook_routes(path: str | Path) -> WebhookRouteConfig:
    p = Path(path)
    raw = p.read_text(encoding="utf-8")
    data = json.loads(raw) if p.suffix.lower() == ".json" else tomllib.loads(raw)
    return WebhookRouteConfig.model_validate(data)


def _resolve_override(
    routes: WebhookRouteConfig,
    session_labels: dict[str, str],
) -> HarnessModelOverride | None:
    hid = session_labels.get("rsi.harness_id")
    if hid and hid in routes.by_harness_id:
        return routes.by_harness_id[hid]
    hname = session_labels.get("rsi.harness_name")
    if hname and hname in routes.by_harness_name:
        return routes.by_harness_name[hname]
    return routes.default


def handle_control_hook(routes: WebhookRouteConfig, invocation: dict[str, Any]) -> dict[str, Any]:
    """Pure dispatcher implementing ragents ControlHookInvocation -> ControlHookResult."""
    hook_name = invocation.get("hook_name")
    payload = invocation.get("payload") or {}

    if hook_name == "before_model_request":
        labels = payload.get("session_labels") or {}
        override = _resolve_override(routes, labels)
        if override is None:
            return {"ok": True, "output": {"action": "continue"}}

        req_body = dict(payload.get("request_body") or {})
        mutated = False
        if override.temperature is not None:
            req_body["temperature"] = override.temperature
            mutated = True
        if override.max_output_tokens is not None:
            req_body["max_output_tokens"] = override.max_output_tokens
            mutated = True
        if override.reasoning is not None:
            req_body["reasoning"] = override.reasoning
            mutated = True
        for k, v in override.extra_body.items():
            req_body[k] = v
            mutated = True

        out: dict[str, Any] = {"action": "continue"}
        if mutated:
            out["request_body"] = req_body
        if override.override_base_url:
            out["override_base_url"] = override.override_base_url
        if override.upsert_headers:
            out["upsert_headers"] = dict(override.upsert_headers)
        return {"ok": True, "output": out}

    if hook_name == "after_model_response":
        return {"ok": True, "output": {"action": "continue"}}

    if hook_name == "evaluate_permission":
        cap = payload.get("capability") or {}
        if cap.get("type") == "http":
            host = (cap.get("host") or "").lower()
            if any(host == d.lower() or host.endswith("." + d.lower().lstrip(".")) for d in routes.denied_hosts):
                return {
                    "ok": True,
                    "output": {
                        "decision": "deny",
                        "reason": f"blocked by RSI webhook policy ({host})",
                    },
                }
        return {"ok": True, "output": {"decision": "abstain"}}

    return {"ok": False, "error": f"unsupported hook_name '{hook_name}'"}


def create_webhook_app(routes: WebhookRouteConfig) -> Starlette:
    async def hook_endpoint(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            return JSONResponse({"ok": False, "error": f"invalid JSON: {exc}"}, status_code=400)
        result = handle_control_hook(routes, body)
        return JSONResponse(result)

    async def health(_request: Request) -> JSONResponse:
        return JSONResponse({"ok": True})

    return Starlette(
        routes=[
            Route("/", hook_endpoint, methods=["POST"]),
            Route("/hook", hook_endpoint, methods=["POST"]),
            Route("/health", health, methods=["GET"]),
        ]
    )
