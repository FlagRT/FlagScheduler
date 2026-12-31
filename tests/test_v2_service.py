"""OIP V2 contract tests against the FastAPI app and its real TCP entry point."""
import asyncio
import functools
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from types import SimpleNamespace

import pytest

from flagscheduler.config import parse_config
from flagscheduler.runtime import NodeRuntime

ROOT = Path(__file__).resolve().parents[1]
# 协议核对夹具后端放在 examples/（配置里以 python: 路径引用），与真实启动方式一致地经 PYTHONPATH 加载。
sys.path.insert(0, str(ROOT / "examples"))

from v2_protocol_fixture import DIMENSIONS, ProtocolFixtureBackend  # noqa: E402
HAS_API = all(importlib.util.find_spec(name) is not None for name in ("fastapi", "uvicorn", "httpx"))
HAS_TORCH = importlib.util.find_spec("torch") is not None
CONFIG = json.loads((ROOT / "examples/flagscheduler.service.protocol-check.json").read_text())

pytestmark = pytest.mark.skipif(
    not HAS_API, reason="需要 HTTP 测试依赖：pip install flagscheduler[api,test]")

EMBED_REQUEST = {"id": "emb-1", "inputs": [{"name": "text", "shape": [-1], "datatype": "BYTES",
                                            "data": ["第一个文本", "second text", "第三个"]}], "outputs": [{"name": "embedding"}]}
DIN_REQUEST = {"id": "din-1", "inputs": [
    {"name": "sequence_length", "shape": [-1], "datatype": "INT64", "data": [3, 1]},
    {"name": "item_ids", "shape": [-1], "datatype": "INT64", "data": [10, 11, 12, 20]},
    {"name": "cate_ids", "shape": [-1], "datatype": "INT64", "data": [1, 2, 3, 4]},
    {"name": "target_item", "shape": [-1], "datatype": "INT64", "data": [30, 31]},
    {"name": "target_cate", "shape": [-1], "datatype": "INT64", "data": [5, 6]}]}


def run(scenario, timeout=30):
    return asyncio.run(asyncio.wait_for(scenario(), timeout=timeout))


def async_test(function):
    """仓库约定：不依赖 pytest-asyncio，协程用例由 asyncio.run 驱动。"""
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        return run(functools.partial(function, *args, **kwargs), timeout=120)
    return wrapper


async def serving(*, config=None, backend_factory=None):
    import httpx
    from flagscheduler.v2.service import create_app

    node = NodeRuntime(parse_config({**CONFIG, **(config or {})}),
                       **({"backend_factory": backend_factory} if backend_factory else {}))
    app = create_app(node)
    lifespan = app.router.lifespan_context(app)
    await lifespan.__aenter__()
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                               base_url="http://flagscheduler")
    return SimpleNamespace(node=node, client=client,
                           stop=functools.partial(lifespan.__aexit__, None, None, None))


def call(client, method, path, body=None, raw=None):
    """发请求并返回 (状态码, 解析后的 JSON 或原始文本)。"""
    content = raw if raw is not None else (None if body is None else json.dumps(body).encode())
    return client.request(method, path, content=content,
                          headers={"content-type": "application/json"} if content else {})


def assert_tensor(tensor, name, datatype, shape):
    assert tensor["name"] == name and tensor["datatype"] == datatype
    assert tensor["shape"] == shape


@async_test
async def test_same_client_and_endpoint_call_both_models():
    s = await serving()
    try:
        embedding = await call(s.client, "POST", "/v2/models/text-embedding/infer", EMBED_REQUEST)
        assert embedding.status_code == 200, embedding.text
        body = embedding.json()
        assert body["model_name"] == "text-embedding" and body["id"] == "emb-1"
        assert body["model_version"] is None and body["parameters"] is None
        assert body["outputs"][0]["parameters"] is None
        assert_tensor(body["outputs"][0], "embedding", "FP32", [3, DIMENSIONS])
        assert len(body["outputs"][0]["data"]) == 3 * DIMENSIONS

        din = await call(s.client, "POST", "/v2/models/din/infer", DIN_REQUEST)
        assert din.status_code == 200, din.text
        body = din.json()
        assert body["model_name"] == "din"
        assert_tensor(body["outputs"][0], "score", "FP32", [2, 1])
        assert len(body["outputs"][0]["data"]) == 2
        # DIN 两条样本在运行时里是两个独立请求，被组批成一批执行。
        din_batches = [b for b in s.node.snapshot()["recent_batches"] if b["binding"] == "din"]
        assert [b["request_ids"] for b in din_batches] == [["din-1:0", "din-1:1"]]
        assert s.node.snapshot()["failed"] == 0
    finally:
        await s.client.aclose()
        await s.stop()


@async_test
async def test_unknown_model_is_a_clear_404():
    s = await serving()
    try:
        response = await call(s.client, "POST", "/v2/models/no-such-model/infer", EMBED_REQUEST)
        assert response.status_code == 404
        assert "no-such-model" in response.json()["error"] and "does not exist" in response.json()["error"]
        assert s.node.snapshot()["active"] == 0
    finally:
        await s.client.aclose()
        await s.stop()


@pytest.mark.parametrize("mutation, reason", [
    ("unknown tensor", "unknown input tensor"),
    ("wrong datatype", "must have datatype"),
    ("shape mismatch", "declares shape"),
    ("empty text", "nonempty string"),
])
@async_test
async def test_invalid_embedding_input_is_400_and_nothing_is_accepted(mutation, reason):
    s = await serving()
    try:
        body = json.loads(json.dumps(EMBED_REQUEST))
        tensor = body["inputs"][0]
        if mutation == "unknown tensor":
            tensor["name"] = "texts"
        elif mutation == "wrong datatype":
            tensor["datatype"] = "FP32"
        elif mutation == "shape mismatch":
            tensor["shape"] = [7]
        else:
            tensor["data"] = ["ok", " "]
        response = await call(s.client, "POST", "/v2/models/text-embedding/infer", body)
        assert response.status_code == 400, response.text
        assert reason in response.json()["error"]
        assert s.node.snapshot()["active"] == 0 and s.node.completed == 0
        assert not [e for e in s.node.events.recent() if e["kind"] == "request_accepted"]
    finally:
        await s.client.aclose()
        await s.stop()


@async_test
async def test_invalid_din_feature_is_rejected_before_any_request_is_accepted():
    s = await serving()
    try:
        body = json.loads(json.dumps(DIN_REQUEST))
        body["inputs"][1]["data"][0] = 50000  # 超出 item_vocab
        response = await call(s.client, "POST", "/v2/models/din/infer", body)
        assert response.status_code == 400
        assert "exceeds bound" in response.json()["error"]
        assert s.node.completed == 0 and s.node.snapshot()["active"] == 0
    finally:
        await s.client.aclose()
        await s.stop()


@async_test
async def test_schema_violation_and_malformed_json_are_400_not_422():
    s = await serving()
    try:
        response = await call(s.client, "POST", "/v2/models/text-embedding/infer",
                              {"id": "x", "inputs": "not-a-list"})
        assert response.status_code == 400, response.text
        assert "invalid inference request" in response.json()["error"]
        response = await call(s.client, "POST", "/v2/models/text-embedding/infer", raw=b"{not json")
        assert response.status_code == 400, response.text
        assert "error" in response.json()
    finally:
        await s.client.aclose()
        await s.stop()


@async_test
async def test_reused_request_id_is_rejected_without_resubmitting():
    s = await serving()
    try:
        assert (await call(s.client, "POST", "/v2/models/text-embedding/infer", EMBED_REQUEST)).status_code == 200
        again = await call(s.client, "POST", "/v2/models/text-embedding/infer", EMBED_REQUEST)
        assert again.status_code == 400 and "already used" in again.json()["error"]
        assert s.node.completed == 3
    finally:
        await s.client.aclose()
        await s.stop()


@async_test
async def test_unready_model_refuses_inference():
    import httpx
    from flagscheduler.v2.service import create_app

    node = NodeRuntime(parse_config(CONFIG))
    app = create_app(node)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://flagscheduler") as client:
        response = await call(client, "POST", "/v2/models/text-embedding/infer", EMBED_REQUEST)
        assert response.status_code == 503 and "not ready" in response.json()["error"]
        assert (await call(client, "GET", "/v2/models/text-embedding/ready")).status_code == 503
        assert node.snapshot()["active"] == 0 and node.completed == 0
        async with app.router.lifespan_context(app):
            assert (await call(client, "GET", "/v2/models/text-embedding/ready")).json() == {
                "name": "text-embedding", "ready": True}


@async_test
async def test_metadata_health_and_listing_endpoints():
    s = await serving()
    try:
        server = await call(s.client, "GET", "/v2")
        assert server.status_code == 200 and server.json()["name"] == "flagscheduler"
        assert (await call(s.client, "GET", "/v2/health/live")).json() == {"live": True}
        assert (await call(s.client, "GET", "/v2/health/ready")).json() == {"ready": True}
        assert sorted((await call(s.client, "GET", "/v2/models")).json()["models"]) == ["din", "text-embedding"]
        metadata = (await call(s.client, "GET", "/v2/models/din")).json()
        assert metadata["name"] == "din"
        assert [t["name"] for t in metadata["inputs"]] == [
            "sequence_length", "item_ids", "cate_ids", "target_item", "target_cate"]
        score = metadata["outputs"][0]
        assert (score["name"], score["datatype"], score["shape"]) == ("score", "FP32", [-1, 1])
        embedding = (await call(s.client, "GET", "/v2/models/text-embedding")).json()
        text = embedding["inputs"][0]
        assert (text["name"], text["datatype"], text["shape"]) == ("text", "BYTES", [-1])
        assert (await call(s.client, "GET", "/v2/models/ghost")).status_code == 404
    finally:
        await s.client.aclose()
        await s.stop()


@async_test
async def test_lifecycle_events_are_correlated_by_request_id():
    s = await serving()
    try:
        assert (await call(s.client, "POST", "/v2/models/text-embedding/infer", EMBED_REQUEST)).status_code == 200
        events = s.node.events.recent()
        arrival = next(e for e in events if e["kind"] == "api_received")
        assert arrival["request_id"] == "emb-1" and arrival["request_ids"] == [f"emb-1:{i}" for i in range(3)]
        trace = {}
        for event in events:
            if "request_ids" in event and event["kind"] in ("batch_selected", "batch_dispatched"):
                for rid in event["request_ids"]:
                    trace.setdefault(rid, []).append(event["kind"])
            elif event["kind"] in ("request_accepted", "request_finished"):
                trace.setdefault(event["request_id"], []).append(event["kind"])
        for index in range(3):
            # API 到达 → 接纳 → 组批器选中 → 提交后端 → 完成，五个事件可按请求 ID 区分。
            assert trace[f"emb-1:{index}"] == ["request_accepted", "batch_selected",
                                                "batch_dispatched", "request_finished"]
        selected = next(e for e in events if e["kind"] == "batch_selected")
        dispatched = next(e for e in events if e["kind"] == "batch_dispatched")
        assert selected["seq"] < dispatched["seq"]  # 选中与提交是两个先后发生的阶段
    finally:
        await s.client.aclose()
        await s.stop()


@async_test
async def test_client_disconnect_does_not_cancel_accepted_requests():
    entered, release = threading.Event(), threading.Event()

    class Gated(ProtocolFixtureBackend):
        def execute(self, inputs):
            entered.set()
            if not release.wait(10):
                raise RuntimeError("gate was never released")
            return super().execute(inputs)

    s = await serving(backend_factory=Gated)
    try:
        pending = asyncio.create_task(call(s.client, "POST", "/v2/models/text-embedding/infer", EMBED_REQUEST))
        assert await asyncio.to_thread(entered.wait, 5)
        pending.cancel()  # 客户端在执行期间断开
        with pytest.raises(asyncio.CancelledError):
            await pending
        stages = [s.node.stage(f"emb-1:{i}") for i in range(3)]
        assert stages == ["submitted"] * 3  # 断开没有改变已接纳请求的状态
        release.set()
        for _ in range(100):
            if all(s.node.result(f"emb-1:{i}") is not None and s.node.result(f"emb-1:{i}")["status"] == "completed"
                   for i in range(3)):
                break
            await asyncio.sleep(0.01)
        assert [s.node.result(f"emb-1:{i}")["status"] for i in range(3)] == ["completed"] * 3
        assert s.node.cancelled == 0
    finally:
        release.set()
        await s.client.aclose()
        await s.stop()


@async_test
async def test_capacity_limit_answers_503_without_accepting_anything():
    s = await serving(config={"max_pending": 2})
    try:
        response = await call(s.client, "POST", "/v2/models/text-embedding/infer", EMBED_REQUEST)
        assert response.status_code == 503 and "capacity" in response.json()["error"]
        assert s.node.snapshot()["active"] == 0
        small = json.loads(json.dumps(EMBED_REQUEST))
        small["inputs"][0]["data"] = small["inputs"][0]["data"][:2]
        assert (await call(s.client, "POST", "/v2/models/text-embedding/infer", small)).status_code == 200
    finally:
        await s.client.aclose()
        await s.stop()


@async_test
async def test_second_item_over_planner_length_limit_rejects_entire_request():
    received = []
    metered = []

    class Recording(ProtocolFixtureBackend):
        def count_cost(self, payload):
            metered.append(payload)
            return super().count_cost(payload)

        def execute(self, inputs):
            received.extend(item.request_id for item in inputs)
            return super().execute(inputs)

    s = await serving(backend_factory=Recording)
    try:
        body = json.loads(json.dumps(EMBED_REQUEST))
        body["inputs"][0]["data"] = ["valid", "long " * 1025]
        route = "/v2/models/text-embedding/infer"
        response = await call(s.client, "POST", route, body)
        assert response.status_code == 400
        assert "1024" in response.json()["error"]
        assert received == []
        assert s.node.snapshot()["active"] == 0
        assert not [e for e in s.node.events.recent() if e["kind"] == "request_accepted"]

        body["inputs"][0]["data"] = ["valid", "shortened"]
        assert (await call(s.client, "POST", route, body)).status_code == 200
        assert received == ["emb-1:0", "emb-1:1"]
        assert metered == ["valid", "long " * 1025, "valid", "shortened"]
    finally:
        await s.client.aclose()
        await s.stop()


@async_test
async def test_backend_failure_is_reported_and_leaves_no_request_active():
    class Broken(ProtocolFixtureBackend):
        def execute(self, inputs):
            raise RuntimeError("device failure")

    s = await serving(backend_factory=Broken)
    try:
        response = await call(s.client, "POST", "/v2/models/text-embedding/infer", EMBED_REQUEST)
        assert response.status_code == 500
        assert "device failure" in response.json()["error"]
        assert s.node.failed == 3 and s.node.snapshot()["active"] == 0
    finally:
        await s.client.aclose()
        await s.stop()


@async_test
async def test_shutdown_marks_server_unready_and_drains_accepted_requests():
    entered, release = threading.Event(), threading.Event()

    class Gated(ProtocolFixtureBackend):
        def execute(self, inputs):
            entered.set()
            if not release.wait(5):
                raise TimeoutError("test did not release the backend")
            return super().execute(inputs)

    from flagscheduler.backends import create_backend
    s = await serving(backend_factory=lambda b: Gated(b) if b.id == "text-embedding" else create_backend(b))
    request = asyncio.create_task(call(s.client, "POST", "/v2/models/text-embedding/infer", EMBED_REQUEST))
    stop = None
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        stop = asyncio.create_task(s.stop())
        await asyncio.sleep(0)
        response = await call(s.client, "POST", "/v2/models/text-embedding/infer", EMBED_REQUEST)
        assert response.status_code == 503
        assert (await call(s.client, "GET", "/v2/health/ready")).status_code == 503
        assert (await call(s.client, "GET", "/v2/health/live")).status_code == 200
        assert not stop.done()
        release.set()
        assert (await request).status_code == 200
        await stop
        assert s.node.snapshot()["state"] == "closed" and s.node.completed == 3
    finally:
        release.set()
        await asyncio.gather(request, return_exceptions=True)
        await (stop if stop is not None else s.stop())
        await s.client.aclose()


@async_test
async def test_versioned_paths_match_the_served_binding():
    s = await serving()
    try:
        path = "/v2/models/text-embedding/versions/default"
        assert (await call(s.client, "GET", path)).json()["versions"] == ["default"]
        assert (await call(s.client, "GET", path + "/ready")).status_code == 200
        other = "/v2/models/text-embedding/versions/unknown"
        assert (await call(s.client, "GET", other)).status_code == 404
        assert (await call(s.client, "POST", other + "/infer", EMBED_REQUEST)).status_code == 404
        assert s.node.completed == 0
        inferred = await call(s.client, "POST", path + "/infer", EMBED_REQUEST)
        assert inferred.status_code == 200
        assert inferred.json()["model_version"] == "default" and s.node.completed == 3
    finally:
        await s.client.aclose()
        await s.stop()


def test_server_startup_pins_a_single_worker_and_disposes_the_runtime(monkeypatch):
    import uvicorn
    from flagscheduler.v2 import service
    captured = {}

    class FakeServer:
        def __init__(self, config):
            captured["config"] = config

        def handle_exit(self, signum, frame):
            pass

        def run(self):
            raise KeyboardInterrupt

    original_dispose = NodeRuntime.dispose

    def dispose(node):
        captured["disposed"] = True
        original_dispose(node)

    monkeypatch.setattr(uvicorn, "Server", FakeServer)
    monkeypatch.setattr(NodeRuntime, "dispose", dispose)
    with pytest.raises(KeyboardInterrupt):
        service.serve(str(ROOT / "examples/flagscheduler.service.protocol-check.json"), http_port=0)
    config = captured["config"]
    assert config.workers == 1 and config.host == "127.0.0.1"
    assert list(config.app.state.models) == ["text-embedding", "din"]
    assert captured["disposed"]
    assert "workers" not in service.serve.__annotations__


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def http(method, path, base, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(base + path, data=data, method=method,
                                     headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


@pytest.mark.skipif(not HAS_TORCH, reason="端到端用例需要 CPU 上的 torch")
def test_real_fastapi_server_serves_two_models_over_tcp_and_stops_cleanly(tmp_path):
    port = free_port()
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "examples")]), "FLAGSCHEDULER_STATE_DIR": str(tmp_path / "state"),
           "TORCH_DEVICE_BACKEND_AUTOLOAD": "0", "PYTHONDONTWRITEBYTECODE": "1"}
    log = (tmp_path / "server.log").open("w+", encoding="utf-8")
    process = subprocess.Popen(
        [sys.executable, "-B", "-m", "flagscheduler.v2", "--config",
         str(ROOT / "examples/flagscheduler.service.protocol-check.json"), "--http-port", str(port)],
        cwd=tmp_path, env=env, stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 180
        while True:
            if process.poll() is not None:
                log.flush()
                log.seek(0)
                pytest.fail("server exited before becoming ready:\n" + log.read()[-3000:])
            try:
                if http("GET", "/v2/health/ready", base)[0] == 200:
                    break
            except (OSError, ValueError):
                pass
            assert time.monotonic() < deadline, "server did not become ready in time"
            time.sleep(0.2)
        for name in ("text-embedding", "din"):
            assert http("GET", f"/v2/models/{name}/ready", base)[1]["ready"] is True
        for action in ("unload", "load"):
            assert http("POST", f"/v2/repository/models/text-embedding/{action}", base, {})[0] == 404
        assert http("POST", "/v1/models/text-embedding:predict", base, {})[0] == 404
        for path in ("/metrics", "/docs", "/redoc", "/openapi.json"):
            assert http("GET", path, base)[0] == 404
        assert http("GET", "/v2/health/ready", base)[0] == 200
        # 同一地址、同一端点格式、同一客户端（urllib）调用两个模型。
        status, embedding = http("POST", "/v2/models/text-embedding/infer", base, EMBED_REQUEST)
        assert status == 200 and embedding["outputs"][0]["shape"] == [3, DIMENSIONS]
        status, din = http("POST", "/v2/models/din/infer", base, DIN_REQUEST)
        assert status == 200 and din["outputs"][0]["shape"] == [2, 1]
        assert http("POST", "/v2/models/none/infer", base, EMBED_REQUEST)[0] == 404
        bad = json.loads(json.dumps(DIN_REQUEST))
        bad["inputs"][1]["data"] = [999999]
        assert http("POST", "/v2/models/din/infer", base, bad)[0] == 400
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=90) == 0
        log.seek(0)
        assert f"Uvicorn running on http://127.0.0.1:{port}" in log.read()
        events = [json.loads(line) for line in (tmp_path / ".tmp/v2-protocol-events.jsonl").read_text().splitlines()]
        finished = [e for e in events if e["kind"] == "request_finished"]
        accepted = [e for e in events if e["kind"] == "request_accepted"]
        assert len(accepted) == 5 and len(finished) == 5  # 停机前所有已接纳请求都到了终态
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=30)
        log.close()


def scheduling_params(**params):
    body = json.loads(json.dumps(EMBED_REQUEST))
    body["parameters"] = params
    return body


@async_test
async def test_request_priority_and_deadline_override_binding_defaults():
    sent: list = []
    s = await serving()
    original = s.node.submit_many

    def spy(requests):
        sent.extend(requests)
        return original(requests)

    s.node.submit_many = spy
    try:
        response = await call(s.client, "POST", "/v2/models/text-embedding/infer",
                              scheduling_params(priority=3, slo_ms=250))
        assert response.status_code == 200, response.text
        assert [(r.priority, r.slo_ms) for r in sent] == [(3, 250.0)] * len(sent)

        sent.clear()
        second = json.loads(json.dumps(EMBED_REQUEST))
        second["id"] = "emb-2"          # 同一 id 复用会被内部按重复请求拒绝（既有行为）
        assert (await call(s.client, "POST", "/v2/models/text-embedding/infer",
                           second)).status_code == 200
        # 未给请求级参数时沿用 binding 的 served 值（本例都未声明，即 0 / None）
        assert [(r.priority, r.slo_ms) for r in sent] == [(0, None)] * len(sent)
    finally:
        await s.client.aclose()
        await s.stop()


@pytest.mark.parametrize("params, message", [
    ({"priority": 1.5}, "parameters.priority must be an integer"),
    ({"priority": "high"}, "parameters.priority must be an integer"),
    ({"priority": True}, "parameters.priority must be an integer"),
    ({"slo_ms": 0}, "parameters.slo_ms must be a positive finite number"),
    ({"slo_ms": -5}, "parameters.slo_ms must be a positive finite number"),
    ({"slo_ms": "fast"}, "parameters.slo_ms must be a positive finite number"),
])
@async_test
async def test_invalid_scheduling_parameters_are_400_and_nothing_is_accepted(params, message):
    s = await serving()
    try:
        response = await call(s.client, "POST", "/v2/models/text-embedding/infer",
                              scheduling_params(**params))
        assert response.status_code == 400, response.text
        assert message in response.json()["error"]
        assert s.node.completed == 0 and s.node.snapshot()["active"] == 0
    finally:
        await s.client.aclose()
        await s.stop()


@async_test
async def test_unknown_parameters_are_ignored():
    s = await serving()
    try:
        response = await call(s.client, "POST", "/v2/models/text-embedding/infer",
                              scheduling_params(priority=1, tenant="acme", trace=True))
        assert response.status_code == 200, response.text
        assert s.node.completed == len(EMBED_REQUEST["inputs"][0]["data"])
    finally:
        await s.client.aclose()
        await s.stop()
