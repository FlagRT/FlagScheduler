import asyncio
import json
from pathlib import Path

from flagscheduler.config import load_config
from flagscheduler.runtime import NodeRuntime
from flagscheduler.server import start_server


def test_loopback_status_inference_lookup_and_rejection():
    async def scenario():
        node = NodeRuntime(load_config(str(Path(__file__).resolve().parents[1] / "examples/flagscheduler.mock.json")))
        await node.start()
        server = await start_server(node, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        async def request(method, path, body=b""):
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(f"{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
            await writer.drain()
            raw = await reader.read()
            writer.close()
            await writer.wait_closed()
            head, value = raw.split(b"\r\n\r\n", 1)
            return int(head.split()[1]), json.loads(value)
        try:
            status, state = await request("GET", "/v1/status")
            assert status == 200 and state["state"] == "accepting"
            body = json.dumps({"request_id": "http-1", "binding": "qwen-embed", "payload": "hello"}).encode()
            status, result = await request("POST", "/v1/infer", body)
            assert status == 200 and result["output"]["mock"]
            status, found = await request("GET", "/v1/results/http-1")
            assert found == result
            assert (await request("POST", "/v1/infer", body))[0] == 400
            assert (await request("GET", "/v1/results/unknown"))[0] == 404
            assert (await request("POST", "/v1/infer", b"{bad json"))[0] == 400
        finally:
            server.close()
            await server.wait_closed()
            await node.stop()
    asyncio.run(asyncio.wait_for(scenario(), 5))


def test_cancel_endpoint_and_prometheus_metrics():
    async def scenario():
        node = NodeRuntime(load_config(str(Path(__file__).resolve().parents[1] / "examples/flagscheduler.mock.json")))
        await node.start()
        server = await start_server(node, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]

        async def raw_request(method, path, body=b""):
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(f"{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
            await writer.drain()
            response = await reader.read()
            writer.close()
            await writer.wait_closed()
            head, payload = response.split(b"\r\n\r\n", 1)
            return int(head.split()[1]), head.decode(), payload

        try:
            infer = json.dumps({"request_id": "c-1", "binding": "qwen-embed",
                                "payload": "text", "slo_ms": 60000.0}).encode()
            status, _, payload = await raw_request("POST", "/v1/infer", infer)
            assert status == 200 and json.loads(payload)["status"] == "completed"

            status, _, payload = await raw_request(
                "POST", "/v1/cancel",
                json.dumps({"request_id": "c-1"}).encode())
            assert status == 200
            verdict = json.loads(payload)
            assert verdict["status"] == "completed" and verdict["detail"] == "already terminal"

            assert (await raw_request("POST", "/v1/cancel",
                                      json.dumps({"request_id": "ghost"}).encode()))[0] == 400
            assert (await raw_request("POST", "/v1/cancel", b"{}"))[0] == 400

            status, head, metrics_text = await raw_request("GET", "/metrics")
            assert status == 200
            assert "text/plain" in head
            lines = metrics_text.decode().splitlines()
            assert "# TYPE flagscheduler_requests_total counter" in lines
            assert 'flagscheduler_requests_total{status="completed"} 1' in lines
            assert any(line.startswith("flagscheduler_e2e_ms{binding=") for line in lines)
        finally:
            server.close()
            await server.wait_closed()
            await node.stop()
    asyncio.run(asyncio.wait_for(scenario(), 5))
