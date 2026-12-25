from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Self

import httpx


class RagentsApiError(RuntimeError):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code
        self.message = message


class RagentsApiClient:
    """Async HTTP + SSE client for ragents-apiserver."""

    def __init__(
        self,
        base_url: str,
        auth_token: str | None = None,
        timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        headers: dict[str, str] = {}
        if auth_token:
            headers["Authorization"] = f"Bearer {auth_token}"
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers=headers,
            timeout=httpx.Timeout(timeout, read=None),
            transport=transport,
        )

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    def _raise_for_status(self, resp: httpx.Response) -> Any:
        if resp.status_code >= 400:
            raise RagentsApiError(resp.status_code, resp.text)
        if not resp.content:
            return None
        return resp.json()

    async def list_nodes(self) -> list[dict[str, Any]]:
        resp = await self._client.get("/api/v1/nodes")
        return list(self._raise_for_status(resp))

    async def get_cluster(self) -> dict[str, Any]:
        resp = await self._client.get("/api/v1/cluster")
        return dict(self._raise_for_status(resp))

    async def patch_cluster(self, patch: dict[str, Any]) -> dict[str, Any]:
        resp = await self._client.patch("/api/v1/cluster", json=patch)
        return dict(self._raise_for_status(resp))

    async def get_cluster_extensions(self) -> dict[str, Any]:
        resp = await self._client.get("/api/v1/cluster/extensions")
        return dict(self._raise_for_status(resp))

    async def get_node(self, node_id: str) -> dict[str, Any] | None:
        resp = await self._client.get(f"/api/v1/nodes/{node_id}")
        if resp.status_code == 404:
            return None
        return dict(self._raise_for_status(resp))

    async def patch_node(self, node_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        resp = await self._client.patch(f"/api/v1/nodes/{node_id}", json=patch)
        return dict(self._raise_for_status(resp))

    async def list_models(self) -> dict[str, Any]:
        resp = await self._client.get("/api/v1/models")
        return dict(self._raise_for_status(resp))

    async def create_session(self, payload: dict[str, Any]) -> dict[str, Any]:
        resp = await self._client.post("/api/v1/sessions", json=payload)
        return dict(self._raise_for_status(resp))

    async def get_session(self, session_id: str) -> dict[str, Any] | None:
        resp = await self._client.get(f"/api/v1/sessions/{session_id}")
        if resp.status_code == 404:
            return None
        return dict(self._raise_for_status(resp))

    async def patch_session(self, session_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        resp = await self._client.patch(f"/api/v1/sessions/{session_id}", json=patch)
        return dict(self._raise_for_status(resp))

    async def close_session(self, session_id: str) -> dict[str, Any]:
        return await self.patch_session(session_id, {"mut_spec": {"desired_phase": "closed"}})

    async def get_session_context(
        self,
        session_id: str,
        *,
        mode: str = "full",
        include_batches: bool = True,
    ) -> dict[str, Any]:
        resp = await self._client.get(
            f"/api/v1/sessions/{session_id}/context",
            params={"mode": mode, "include_batches": str(include_batches).lower()},
        )
        return dict(self._raise_for_status(resp))

    async def list_session_activations(self, session_id: str) -> list[dict[str, Any]]:
        resp = await self._client.get(f"/api/v1/sessions/{session_id}/activations")
        return list(self._raise_for_status(resp))

    async def get_activation(self, activation_id: str) -> dict[str, Any] | None:
        resp = await self._client.get(f"/api/v1/activations/{activation_id}")
        if resp.status_code == 404:
            return None
        return dict(self._raise_for_status(resp))

    async def patch_activation(self, activation_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        resp = await self._client.patch(f"/api/v1/activations/{activation_id}", json=patch)
        return dict(self._raise_for_status(resp))

    async def cancel_activation(self, activation_id: str) -> dict[str, Any]:
        return await self.patch_activation(
            activation_id, {"mut_spec": {"desired_phase": "cancelled"}}
        )

    async def read_events(
        self,
        *,
        session_id: str | None = None,
        after_rv: int = 0,
        mode: str = "full",
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"after_rv": after_rv, "mode": mode}
        if session_id is not None:
            params["session_id"] = session_id
        resp = await self._client.get("/api/v1/events", params=params)
        return list(self._raise_for_status(resp))

    async def watch_events(
        self,
        *,
        session_id: str | None = None,
        after_rv: int = 0,
        mode: str = "full",
    ) -> AsyncIterator[dict[str, Any]]:
        params: dict[str, Any] = {"after_rv": after_rv, "mode": mode}
        if session_id is not None:
            params["session_id"] = session_id

        async with self._client.stream("GET", "/api/v1/watch", params=params) as resp:
            if resp.status_code >= 400:
                body = await resp.aread()
                raise RagentsApiError(resp.status_code, body.decode("utf-8", errors="replace"))

            data_lines: list[str] = []
            async for raw_line in resp.aiter_lines():
                line = raw_line.rstrip("\r")
                if line == "":
                    if data_lines:
                        payload_str = "\n".join(data_lines)
                        data_lines.clear()
                        try:
                            yield json.loads(payload_str)
                        except json.JSONDecodeError:
                            continue
                    continue
                if line.startswith(":"):
                    continue
                if line.startswith("data:"):
                    val = line[5:].removeprefix(" ")
                    data_lines.append(val)

            if data_lines:
                payload_str = "\n".join(data_lines)
                try:
                    yield json.loads(payload_str)
                except json.JSONDecodeError:
                    pass


class ParallelSupervisorClient:
    """Async Unix Domain Socket client for main ragents-daemon ParallelSupervisor."""

    def __init__(self, socket_path: str | Path) -> None:
        self.socket_path = Path(socket_path).expanduser()

    async def request(self, payload: dict[str, Any], timeout: float = 15.0) -> dict[str, Any]:
        async def _call() -> dict[str, Any]:
            reader, writer = await asyncio.open_unix_connection(str(self.socket_path))
            try:
                line = json.dumps(payload) + "\n"
                writer.write(line.encode("utf-8"))
                await writer.drain()
                resp_bytes = await reader.readline()
                if not resp_bytes:
                    raise RuntimeError("parallel supervisor closed socket without response")
                return dict(json.loads(resp_bytes.decode("utf-8")))
            finally:
                writer.close()
                await writer.wait_closed()

        return await asyncio.wait_for(_call(), timeout=timeout)

    async def status(self) -> dict[str, Any]:
        return await self.request({"op": "status"})

    async def list_profiles(self) -> dict[str, Any]:
        return await self.request({"op": "list"})

    async def start(self, profile: str) -> dict[str, Any]:
        return await self.request({"op": "start", "profile": profile}, timeout=30.0)

    async def stop(self, profile: str) -> dict[str, Any]:
        return await self.request({"op": "stop", "profile": profile}, timeout=30.0)
