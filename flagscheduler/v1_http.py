"""Opt-in FastAPI routes for the node request API and one-hop embedding relays."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from urllib.parse import quote, urlsplit

from fastapi import HTTPException
from fastapi.responses import JSONResponse, Response

from .contracts import Request, finite_number, positive_int
from .observe import render_prometheus


@dataclass(frozen=True)
class EmbeddingForward:
    url: str
    model: str
    dimensions: int
    timeout_ms: float


def load_forwards(path: str) -> dict[str, EmbeddingForward]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != {"forwards"} or not isinstance(data["forwards"], dict):
        raise ValueError("V1 config must contain a forwards object")
    forwards = {}
    for binding, value in data["forwards"].items():
        if not binding.strip() or not isinstance(value, dict) or not (
                {"upstream", "model", "dimensions"} <= value.keys()
                <= {"upstream", "model", "dimensions", "timeout_ms"}):
            raise ValueError(f"invalid V1 forwarding configuration for {binding!r}")
        upstream, model = value["upstream"], value["model"]
        if not isinstance(upstream, str) or any(c.isspace() for c in upstream):
            raise ValueError("V1 upstream must be a loopback HTTP base URL with a port")
        parsed = urlsplit(upstream)
        if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "::1", "localhost"}
                or not parsed.port or parsed.path not in ("", "/") or parsed.query or parsed.fragment
                or parsed.username is not None or parsed.password is not None):
            raise ValueError("V1 upstream must be a loopback HTTP base URL with a port")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("V1 upstream model must be a nonempty string")
        timeout = finite_number(value.get("timeout_ms", 30000), "timeout_ms", minimum=1)
        url = parsed._replace(path="/v1/embeddings", query="", fragment="").geturl()
        forwards[binding] = EmbeddingForward(url, model,
                                             positive_int(value["dimensions"], "dimensions"), timeout)
    return forwards


def upstream_client():
    try:
        import httpx
    except ImportError as exc:
        raise RuntimeError("V1 forwarding requires flagscheduler[relay]") from exc
    return httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=None)


async def forward_embedding(client, target: EmbeddingForward, request: Request):
    import httpx

    payload = request.payload
    if (not isinstance(payload, dict) or set(payload) != {"messages"}
            or not isinstance(payload["messages"], list) or not payload["messages"]):
        raise HTTPException(400, "forwarded embedding payload must contain a nonempty messages array")
    # vLLM priorities are signed int64 and lower values run first.
    priority = -request.priority
    if not -(2**63) <= priority < 2**63:
        raise HTTPException(400, "priority is outside the upstream range")
    body = {"model": target.model, "request_id": request.request_id, "messages": payload["messages"],
            "priority": priority, "encoding_format": "float", "add_generation_prompt": True}
    timeout_ms = min(target.timeout_ms, request.slo_ms) if request.slo_ms is not None else target.timeout_ms
    started = time.monotonic()
    record = {"schema_version": 1, "request_id": request.request_id, "binding": request.binding}

    def timed_out():
        return JSONResponse({**record, "status": "timed_out", "elapsed_ms": (time.monotonic() - started) * 1000,
                             "detail": "gateway wait deadline exceeded"}, status_code=504)

    if timeout_ms == 0:
        return timed_out()
    try:
        # vLLM's HTTP pooling server uses the header to build the engine request ID.
        headers = {"X-Request-Id": quote(request.request_id, safe="")}
        async with asyncio.timeout(timeout_ms / 1000):
            reply = await client.post(target.url, json=body, headers=headers)
    except (TimeoutError, httpx.TimeoutException):
        return timed_out()
    except httpx.RequestError as exc:
        raise HTTPException(502, "embedding upstream is unavailable") from exc
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, "forwarded messages must be JSON serializable") from exc
    if reply.status_code in (400, 422):
        raise HTTPException(400, "embedding upstream rejected the input")
    if reply.status_code in (429, 503):
        raise HTTPException(503, "embedding upstream is busy or unavailable")
    if reply.status_code != 200:
        raise HTTPException(502, f"embedding upstream returned HTTP {reply.status_code}")
    try:
        data = reply.json()["data"]
        if not isinstance(data, list) or len(data) != 1 or data[0]["index"] != 0:
            raise ValueError("expected one embedding")
        vector = data[0]["embedding"]
        if not isinstance(vector, list) or len(vector) != target.dimensions or not all(
                type(x) in (int, float) and math.isfinite(x) for x in vector):
            raise ValueError("unexpected embedding dimensions or values")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise HTTPException(502, "embedding upstream returned an invalid result") from exc
    return {**record, "status": "completed", "elapsed_ms": (time.monotonic() - started) * 1000,
            "output": vector}


def add_v1_routes(app, node, forwards: dict[str, EmbeddingForward]) -> None:
    overlap = forwards.keys() & node.bindings.keys()
    if overlap:
        raise ValueError(f"V1 forwarding bindings overlap node bindings: {sorted(overlap)}")

    @app.post("/v1/infer")
    async def infer(body: dict):
        try:
            request = Request.from_dict(body)
        except (ValueError, OverflowError) as exc:
            raise HTTPException(400, str(exc)) from exc
        target = forwards.get(request.binding)
        if target is not None:
            if not node.is_accepting():
                raise HTTPException(503, "node is not accepting requests")
            return await forward_embedding(app.state.v1_upstream, target, request)
        try:
            result = await asyncio.shield(node.submit(request))
        except OverflowError as exc:
            raise HTTPException(429, str(exc)) from exc
        except (ValueError, KeyError, TypeError) as exc:
            raise HTTPException(400, str(exc)) from exc
        return JSONResponse(result, status_code=502 if result["status"] == "failed" else 200)

    @app.get("/healthz")
    async def health():
        return {"schema_version": 1, "state": node.snapshot()["state"]}

    @app.get("/v1/status")
    async def status():
        return node.snapshot()

    @app.get("/v1/results/{request_id:path}")
    async def result(request_id: str):
        value = node.result(request_id)
        if value is None:
            raise HTTPException(404, "unknown or evicted request ID")
        return value

    @app.post("/v1/cancel")
    async def cancel(body: dict):
        try:
            return node.cancel(body.get("request_id"))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/metrics")
    async def metrics():
        snapshot = node.snapshot()
        return Response(render_prometheus(snapshot, snapshot.get("metrics", {})),
                        media_type="text/plain; version=0.0.4")
