from __future__ import annotations

import json
import re
import tomllib
from collections import OrderedDict
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

_FENCE_RE = re.compile(r"^\s*```(?:[a-zA-Z0-9_-]+)?\s*\n(.*?)\n```\s*$", re.DOTALL)


class HarnessModelOverride(BaseModel):
    model: str | None = None
    temperature: float | None = None
    max_output_tokens: int | None = None
    reasoning: dict[str, Any] | None = None
    extra_body: dict[str, Any] = Field(default_factory=dict)
    override_base_url: str | None = None
    upsert_headers: dict[str, str] = Field(default_factory=dict)
    strip_markdown_fences: bool = False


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


class WebhookRouteRegistry:
    """Mutable, optional file-backed route registry + activation label cache."""

    def __init__(
        self,
        routes: WebhookRouteConfig | None = None,
        *,
        routes_path: str | Path | None = None,
        max_cached_activations: int = 4096,
    ) -> None:
        self.routes = routes or WebhookRouteConfig()
        self.routes_path = Path(routes_path) if routes_path else None
        self._last_mtime_ns: int | None = (
            self.routes_path.stat().st_mtime_ns
            if self.routes_path and self.routes_path.exists()
            else None
        )
        self._activation_labels: OrderedDict[str, dict[str, str]] = OrderedDict()
        self._max_cached_activations = max_cached_activations

    def maybe_reload(self) -> None:
        if self.routes_path and self.routes_path.exists():
            mtime = self.routes_path.stat().st_mtime_ns
            if mtime != self._last_mtime_ns:
                self.routes = load_webhook_routes(self.routes_path)
                self._last_mtime_ns = mtime

    def upsert_harness_override(
        self,
        harness_id: str,
        override: HarnessModelOverride | dict[str, Any],
    ) -> HarnessModelOverride:
        parsed = (
            override
            if isinstance(override, HarnessModelOverride)
            else HarnessModelOverride.model_validate(override)
        )
        self.routes.by_harness_id[harness_id] = parsed
        return parsed

    def remember_activation(self, activation_id: str | None, labels: dict[str, str]) -> None:
        if not activation_id or not labels:
            return
        self._activation_labels[activation_id] = dict(labels)
        self._activation_labels.move_to_end(activation_id)
        while len(self._activation_labels) > self._max_cached_activations:
            self._activation_labels.popitem(last=False)

    def labels_for_activation(self, activation_id: str | None) -> dict[str, str]:
        if not activation_id:
            return {}
        return self._activation_labels.get(activation_id, {})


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


def _strip_json_fences_in_response(response: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    changed = False
    output = response.get("output")
    if not isinstance(output, list):
        return response, False

    new_output: list[Any] = []
    for item in output:
        if (
            isinstance(item, dict)
            and item.get("type") == "message"
            and item.get("role") == "assistant"
            and isinstance(item.get("content"), list)
        ):
            new_parts: list[Any] = []
            item_changed = False
            for part in item["content"]:
                if (
                    isinstance(part, dict)
                    and part.get("type") == "output_text"
                    and isinstance(part.get("text"), str)
                ):
                    m = _FENCE_RE.match(part["text"])
                    if m:
                        inner = m.group(1).strip()
                        try:
                            json.loads(inner)
                        except json.JSONDecodeError:
                            new_parts.append(part)
                        else:
                            new_part = dict(part)
                            new_part["text"] = inner
                            new_parts.append(new_part)
                            item_changed = True
                            changed = True
                            continue
                new_parts.append(part)
            if item_changed:
                new_item = dict(item)
                new_item["content"] = new_parts
                new_output.append(new_item)
            else:
                new_output.append(item)
        else:
            new_output.append(item)

    if not changed:
        return response, False
    mutated = dict(response)
    mutated["output"] = new_output
    return mutated, True


def handle_control_hook(
    routes_or_registry: WebhookRouteConfig | WebhookRouteRegistry,
    invocation: dict[str, Any],
) -> dict[str, Any]:
    """Pure dispatcher implementing ragents ControlHookInvocation -> ControlHookResult."""
    registry = (
        routes_or_registry
        if isinstance(routes_or_registry, WebhookRouteRegistry)
        else WebhookRouteRegistry(routes_or_registry)
    )
    registry.maybe_reload()
    routes = registry.routes
    hook_name = invocation.get("hook_name")
    payload = invocation.get("payload") or {}

    if hook_name == "before_model_request":
        labels = payload.get("session_labels") or {}
        registry.remember_activation(payload.get("activation_id"), labels)
        override = _resolve_override(routes, labels)
        if override is None:
            return {"ok": True, "output": {"action": "continue"}}

        req_body = dict(payload.get("request_body") or {})
        mutated = False
        if override.model is not None:
            req_body["model"] = override.model
            mutated = True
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
        labels = payload.get("session_labels") or registry.labels_for_activation(
            payload.get("activation_id")
        )
        override = _resolve_override(routes, labels)
        if override and override.strip_markdown_fences:
            resp_obj = payload.get("response")
            if isinstance(resp_obj, dict):
                cleaned, changed = _strip_json_fences_in_response(resp_obj)
                if changed:
                    return {"ok": True, "output": {"action": "continue", "response": cleaned}}
        return {"ok": True, "output": {"action": "continue"}}

    if hook_name == "evaluate_permission":
        cap = payload.get("capability") or {}
        if cap.get("type") == "http":
            host = (cap.get("host") or "").lower()
            if any(
                host == d.lower() or host.endswith("." + d.lower().lstrip("."))
                for d in routes.denied_hosts
            ):
                return {
                    "ok": True,
                    "output": {
                        "decision": "deny",
                        "reason": f"blocked by RSI webhook policy ({host})",
                    },
                }
        return {"ok": True, "output": {"decision": "abstain"}}

    return {"ok": False, "error": f"unsupported hook_name '{hook_name}'"}


def create_webhook_app(
    routes_or_registry: WebhookRouteConfig | WebhookRouteRegistry,
) -> Starlette:
    registry = (
        routes_or_registry
        if isinstance(routes_or_registry, WebhookRouteRegistry)
        else WebhookRouteRegistry(routes_or_registry)
    )

    async def hook_endpoint(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            return JSONResponse({"ok": False, "error": f"invalid JSON: {exc}"}, status_code=400)
        result = handle_control_hook(registry, body)
        return JSONResponse(result)

    async def list_routes(_request: Request) -> JSONResponse:
        registry.maybe_reload()
        return JSONResponse(registry.routes.model_dump(mode="json"))

    async def upsert_route(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            return JSONResponse({"ok": False, "error": f"invalid JSON: {exc}"}, status_code=400)
        harness_id = str(body.get("harness_id") or "").strip()
        override_raw = body.get("override") or {}
        if not harness_id:
            return JSONResponse({"ok": False, "error": "missing harness_id"}, status_code=400)
        parsed = registry.upsert_harness_override(harness_id, override_raw)
        return JSONResponse({"ok": True, "harness_id": harness_id, "override": parsed.model_dump(mode="json")})

    async def health(_request: Request) -> JSONResponse:
        return JSONResponse({"ok": True})

    return Starlette(
        routes=[
            Route("/", hook_endpoint, methods=["POST"]),
            Route("/hook", hook_endpoint, methods=["POST"]),
            Route("/routes", list_routes, methods=["GET"]),
            Route("/routes/upsert", upsert_route, methods=["POST"]),
            Route("/health", health, methods=["GET"]),
        ]
    )


async def register_webhook_override(
    admin_url: str,
    harness_id: str,
    override: dict[str, Any],
) -> dict[str, Any]:
    """Push a per-harness Level-2 interceptor override to a running webhook server."""
    if admin_url.startswith("unix://"):
        sock = admin_url.removeprefix("unix://")
        transport = httpx.AsyncHTTPTransport(uds=sock)
        base = "http://localhost"
    else:
        transport = None
        base = admin_url.rstrip("/")

    async with httpx.AsyncClient(base_url=base, transport=transport, timeout=10.0) as client:
        resp = await client.post(
            "/routes/upsert",
            json={"harness_id": harness_id, "override": override},
        )
        resp.raise_for_status()
        return dict(resp.json())
