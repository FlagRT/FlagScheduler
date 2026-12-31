"""Exercise the optional V1 routes and embedding relay at the HTTP boundary."""

import asyncio
import importlib.util
import json

import pytest

pytestmark = pytest.mark.skipif(
    not all(importlib.util.find_spec(name) for name in ("fastapi", "httpx")),
    reason="requires flagscheduler[api,relay]",
)

LOCAL = {"request_id": "local-1", "binding": "text", "payload": "hello"}
MESSAGES = [{"role": "user", "content": [{"type": "text", "text": "red"},
                                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}}]}]
FORWARDED = {"request_id": "vl-1", "binding": "vision", "priority": 4, "payload": {"messages": MESSAGES}}


def make_node():
    from flagscheduler.config import parse_config
    from flagscheduler.runtime import NodeRuntime

    config = parse_config({"schema_version": 1, "bindings": [{
        "id": "text", "model": "Qwen/Qwen3-Embedding-0.6B", "backend": "mock",
        "policy": {"policy_version": "test", "bucket_upper_bounds": [64], "max_batch_size": 4,
                   "max_total_tokens": 64, "max_wait_ms": 0},
    }]})
    return NodeRuntime(config)


def setup_app(monkeypatch, handler, *, timeout_ms=500):
    import httpx
    from flagscheduler import v1_http
    from flagscheduler.v2.service import create_app

    transport = httpx.MockTransport(handler)
    upstream = httpx.AsyncClient(transport=transport)
    monkeypatch.setattr(v1_http, "upstream_client", lambda: upstream)
    app = create_app(make_node(), v1_forwards={"vision": v1_http.EmbeddingForward(
        "http://127.0.0.1:8000/v1/embeddings", "configured-model", 2, timeout_ms)})
    return app, upstream


def test_v1_uses_one_entry_for_runtime_and_multimodal_forward(monkeypatch):
    import httpx

    calls = []

    def upstream(request):
        calls.append((str(request.url), request.headers["x-request-id"], json.loads(request.content)))
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.2, 0.3]}]})

    app, relay_client = setup_app(monkeypatch, upstream)

    async def run():
        async with app.router.lifespan_context(app), httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            assert (await client.get("/healthz")).json()["state"] == "accepting"
            local = await client.post("/v1/infer", json=LOCAL)
            assert local.status_code == 200 and local.json()["status"] == "completed"
            assert (await client.get("/v1/results/local-1")).json() == local.json()
            assert (await client.post("/v1/cancel", json={"request_id": "local-1"})).json()["detail"] == "already terminal"
            assert (await client.post("/v1/infer", json=LOCAL)).status_code == 400
            assert (await client.get("/v1/status")).json()["completed"] == 1
            assert "flagscheduler_requests_total" in (await client.get("/metrics")).text
            assert (await client.get("/v2/health/ready")).status_code == 200
            assert calls == []

            forwarded = await client.post("/v1/infer", json=FORWARDED)
            assert forwarded.status_code == 200
            assert {k: v for k, v in forwarded.json().items() if k != "elapsed_ms"} == {
                "schema_version": 1, "binding": "vision", "request_id": "vl-1",
                "status": "completed", "output": [0.2, 0.3]}
            assert len(calls) == 1
            assert calls[0] == ("http://127.0.0.1:8000/v1/embeddings", "vl-1", {
                "model": "configured-model", "messages": MESSAGES, "request_id": "vl-1",
                "priority": -4, "encoding_format": "float", "add_generation_prompt": True})
            assert (await client.get("/v1/results/vl-1")).status_code == 404
            assert (await client.post("/v1/infer", json={**FORWARDED, "payload": "invalid"})).status_code == 400
            assert (await client.post("/v1/infer", json={**FORWARDED, "binding": "missing"})).status_code == 400
            assert len(calls) == 1
        assert relay_client.is_closed

    asyncio.run(run())


@pytest.mark.parametrize(("status", "output", "expected"), [
    (200, [0.1], 502), (200, [True, 0.3], 502), (302, [], 502), (400, [], 400),
    (429, [], 503), (500, [], 502), (None, [], 504),
])
def test_v1_maps_upstream_errors_and_applies_a_gateway_deadline(monkeypatch, status, output, expected):
    import httpx

    calls = []

    async def upstream(request):
        calls.append(request.url)
        if status is None:
            await asyncio.sleep(3)
        return httpx.Response(status, json={"data": [{"index": 0, "embedding": output}]},
                              headers={"location": "/redirect"} if status == 302 else {})

    app, _ = setup_app(monkeypatch, upstream)

    async def run():
        async with app.router.lifespan_context(app), httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            body = {**FORWARDED, "slo_ms": 20} if status is None else FORWARDED
            result = await client.post("/v1/infer", json=body)
            assert result.status_code == expected, result.text
            assert len(calls) == 1
            if status is None:
                assert result.json()["status"] == "timed_out"
                assert result.json()["detail"] == "gateway wait deadline exceeded"

    asyncio.run(run())


def test_load_forwards_validates_the_upstream_and_rejects_binding_overlap(tmp_path):
    from flagscheduler.v1_http import load_forwards
    from flagscheduler.v2.service import create_app

    path = tmp_path / "v1.json"
    value = {"upstream": "http://127.0.0.1:8000/", "model": "image", "dimensions": 4096}
    path.write_text(json.dumps({"forwards": {"text": value}}))
    forwards = load_forwards(str(path))
    assert forwards["text"].url == "http://127.0.0.1:8000/v1/embeddings"
    node = make_node()
    try:
        with pytest.raises(ValueError, match="overlap"):
            create_app(node, v1_forwards=forwards)
    finally:
        node.dispose()
    path.write_text(json.dumps({"forwards": {"vision": {**value, "upstream": "http://192.0.2.11:8000"}}}))
    with pytest.raises(ValueError, match="loopback"):
        load_forwards(str(path))
