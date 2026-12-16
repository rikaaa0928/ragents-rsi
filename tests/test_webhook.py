from __future__ import annotations

import httpx

from ragents_rsi.webhook import HarnessModelOverride, WebhookRouteConfig, create_webhook_app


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
