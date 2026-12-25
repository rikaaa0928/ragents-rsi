from __future__ import annotations

import httpx

from ragents_rsi.webhook import (
    HarnessModelOverride,
    WebhookRouteConfig,
    WebhookRouteRegistry,
    create_webhook_app,
)


async def test_webhook_routes_by_harness_id_and_blocks_hosts() -> None:
    routes = WebhookRouteConfig(
        default=HarnessModelOverride(temperature=0.7),
        by_harness_id={
            "hb_1234567890abcdef": HarnessModelOverride(
                temperature=0.0,
                max_output_tokens=2048,
                upsert_headers={"x-rsi-variant": "deterministic"},
            )
        },
        denied_hosts=["evil.example.com"],
    )
    transport = httpx.ASGITransport(app=create_webhook_app(routes))
    async with httpx.AsyncClient(transport=transport, base_url="http://webhook.local") as client:
        resp = await client.post(
            "/hook",
            json={
                "hook_name": "before_model_request",
                "plugin_config": {},
                "payload": {
                    "node_id": "node-1",
                    "session_id": "sess-1",
                    "activation_id": "act-1",
                    "session_labels": {"rsi.harness_id": "hb_1234567890abcdef"},
                    "endpoint": {"model_id": "gemini-3.8-flash", "base_url": "http://x/v1"},
                    "request_body": {"model": "gemini-3.8-flash", "temperature": 0.5},
                },
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is True
        assert data["output"]["action"] == "continue"
        assert data["output"]["request_body"]["temperature"] == 0.0
        assert data["output"]["request_body"]["max_output_tokens"] == 2048
        assert data["output"]["upsert_headers"]["x-rsi-variant"] == "deterministic"

        perm_deny = await client.post(
            "/hook",
            json={
                "hook_name": "evaluate_permission",
                "plugin_config": {},
                "payload": {
                    "node_id": "node-1",
                    "session_id": "sess-1",
                    "activation_id": "act-1",
                    "capability": {
                        "type": "http",
                        "scheme": "https",
                        "host": "sub.evil.example.com",
                        "method": "GET",
                    },
                    "workspace_root": "/tmp/ws",
                },
            },
        )
        assert perm_deny.status_code == 200
        assert perm_deny.json()["output"]["decision"] == "deny"


async def test_webhook_live_upsert_and_after_model_response_fence_strip() -> None:
    registry = WebhookRouteRegistry()
    transport = httpx.ASGITransport(app=create_webhook_app(registry))
    async with httpx.AsyncClient(transport=transport, base_url="http://webhook.local") as client:
        up = await client.post(
            "/routes/upsert",
            json={
                "harness_id": "hb_live123",
                "override": {
                    "temperature": 0.0,
                    "strip_markdown_fences": True,
                    "denied_hosts": ["per-harness.blocked.test"],
                },
            },
        )
        assert up.status_code == 200

        # Stateless after_model_response & evaluate_permission work directly via session_labels
        # without requiring any prior before_model_request call on the same activation
        after_res = await client.post(
            "/hook",
            json={
                "hook_name": "after_model_response",
                "plugin_config": {},
                "payload": {
                    "node_id": "node-1",
                    "session_id": "sess-9",
                    "activation_id": "act-stateless",
                    "session_labels": {"rsi.harness_id": "hb_live123"},
                    "model_id": "gemini-3.8-flash",
                    "duration_ms": 120,
                    "response": {
                        "id": "resp_1",
                        "output": [
                            {
                                "type": "message",
                                "role": "assistant",
                                "content": [
                                    {"type": "output_text", "text": '```json\n{"ok": true}\n```'}
                                ],
                            }
                        ],
                    },
                },
            },
        )
        assert after_res.status_code == 200
        out = after_res.json()["output"]
        assert out["action"] == "continue"
        assert out["response"]["output"][0]["content"][0]["text"] == '{"ok": true}'

        first_hop_perm = await client.post(
            "/hook",
            json={
                "hook_name": "evaluate_permission",
                "plugin_config": {},
                "payload": {
                    "node_id": "node-1",
                    "session_id": "sess-9",
                    "activation_id": "act-stateless",
                    "session_labels": {"rsi.harness_id": "hb_live123"},
                    "capability": {
                        "type": "http",
                        "scheme": "https",
                        "host": "api.per-harness.blocked.test",
                        "method": "GET",
                    },
                    "workspace_root": "/tmp/ws",
                },
            },
        )
        assert first_hop_perm.status_code == 200
        assert first_hop_perm.json()["output"]["decision"] == "deny"
