#!/usr/bin/env python3
"""服务层排空核对：有在途请求时向服务进程发 SIGTERM（真实 vLLM 引擎）。

`NodeRuntime.stop()` 的排空语义已经单独验证；这里验证完整链路：
uvicorn 收到 SIGTERM → 停止接受新连接 → 等待在途 HTTP 请求 → lifespan 关闭 → 运行时排空。

做法：用 `max_inflight=1` 的配置起 `python -m flagscheduler.v2`，并发提交若干条长请求
（只有一条在引擎里执行，其余在运行时排队），约 0.2 秒后向服务进程发 SIGTERM，然后
检查每个客户端都拿到 200 与正确维度的向量、服务进程退出码为 0、日志里有正常关闭。

判据：
- 全部客户端请求返回 200，向量维度一致（已接纳的请求在排空阶段执行完，不被丢弃）
- 服务进程在宽限期内退出，退出码 0
- 日志包含 `Application shutdown complete` 与 `Finished server process`

三态：PASS / 0，FAIL / 1，ERROR / 2。

用法（容器内，映射一张空闲 davinci 卡，`unset VLLM_PLUGINS`）：
    python scripts/npu_drain_check.py --model /models/Qwen3-Embedding-0.6B \
        --expect-version 0.20.2+empty --output /work/.tmp/drain.json
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODEL = "Qwen/Qwen3-Embedding-0.6B"
PORT = 18090
REQUESTS = 5
LONG_WORDS = 1800
SIGTERM_AFTER_S = 0.2
EXIT_TIMEOUT_S = 90


def service_config(model_path: str, expect_version: str, trace_dir: Path) -> dict:
    return {
        "schema_version": 1, "max_pending": 16, "result_history": 64,
        "bindings": [{
            "id": "embedding", "model": MODEL, "backend": "vllm-engine",
            "served": {"name": "embedding", "codec": "embedding"},
            "options": {
                "model_path": model_path, "max_inflight": 1,
                "expect_version": expect_version, "trace_dir": str(trace_dir),
                "llm_options": {
                    "scheduler_cls": "flagscheduler.integrations.vllm_scheduler.FlagScheduler",
                    "scheduling_policy": "priority", "max_model_len": 2048,
                    "max_num_seqs": 8, "max_num_batched_tokens": 4096,
                    "enable_prefix_caching": False, "enforce_eager": True,
                    "gpu_memory_utilization": 0.3}},
            "policy": {"policy_version": "drain", "bucket_upper_bounds": [64, 512, 2048],
                       "max_batch_size": 8, "max_total_tokens": 4096, "max_wait_ms": 0.0}}]}


def call(method: str, path: str, body=None, timeout=60):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data, method=method,
                                     headers={"content-type": "application/json"} if data else {})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.status, json.loads(response.read() or b"{}")


def wait_ready(proc, log_path: Path, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"service exited before ready:\n{log_path.read_text()[-2000:]}")
        try:
            if call("GET", "/v2/health/ready", timeout=2)[0] == 200:
                return
        except (OSError, ValueError):
            pass
        time.sleep(0.5)
    raise RuntimeError("service did not become ready in time")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Drain check: SIGTERM with in-flight requests")
    parser.add_argument("--model", required=True)
    parser.add_argument("--expect-version", required=True)
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    work = Path(tempfile.mkdtemp(prefix="flagscheduler-drain-"))
    config_path = work / "service.json"
    config_path.write_text(json.dumps(service_config(args.model, args.expect_version,
                                                     work / "trace"), indent=2), encoding="utf-8")
    log_path = work / "service.log"
    report = {"schema": "flagscheduler.drain-check/v1", "kind": "real-engine",
              "executed_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
              "requests": REQUESTS, "max_inflight": 1, "sigterm_after_s": SIGTERM_AFTER_S}
    try:
        log = log_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(
            [sys.executable, "-B", "-m", "flagscheduler.v2", "--config", str(config_path),
             "--http-port", str(PORT)], cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
        try:
            started = time.monotonic()
            wait_ready(proc, log_path, 300)
            report["ready_s"] = round(time.monotonic() - started, 1)

            results: list[dict] = []
            lock = threading.Lock()

            def submit(index: int) -> None:
                body = {"id": f"drain-{index}",
                        "inputs": [{"name": "text", "shape": [-1], "datatype": "BYTES",
                                    "data": [f"drain-{index} " + " ".join(["token"] * LONG_WORDS)]}]}
                try:
                    status, payload = call("POST", "/v2/models/embedding/infer", body, timeout=120)
                    vector = (payload.get("outputs") or [{}])[0].get("data") or []
                    record = {"id": body["id"], "status": status, "dims": len(vector),
                              "finite": all(isinstance(v, (int, float)) for v in vector)}
                except Exception as exc:  # noqa: BLE001 - 连接被拒也是结果的一部分
                    record = {"id": body["id"], "error": f"{type(exc).__name__}: {exc}"}
                with lock:
                    results.append(record)

            threads = [threading.Thread(target=submit, args=(i,)) for i in range(REQUESTS)]
            for thread in threads:
                thread.start()
            time.sleep(SIGTERM_AFTER_S)          # 让请求先进入引擎/队列
            report["inflight_at_sigterm"] = proc.poll() is None
            proc.send_signal(signal.SIGTERM)     # 服务进程处理 SIGTERM
            for thread in threads:
                thread.join(timeout=120)
            try:
                report["exit_code"] = proc.wait(timeout=EXIT_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                proc.kill()
                report["exit_code"] = "killed after timeout"
            report["responses"] = sorted(results, key=lambda item: item["id"])
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=30)
            log.close()
        report["log_tail"] = log_path.read_text(encoding="utf-8").strip().splitlines()[-8:]
        report["log_path"] = str(log_path)
    except Exception as exc:  # noqa: BLE001
        report["error"] = {"type": type(exc).__name__, "message": str(exc)[:2000]}
        if args.output:
            _write(args.output, report)
        print(f"overall: ERROR — 无法下判定: {type(exc).__name__}: {str(exc)[:400]}")
        return 2
    passed, checks = judge(report)
    report["checks"] = checks
    if args.output:
        _write(args.output, report)
    for response in report["responses"]:
        print("[response]", json.dumps(response, ensure_ascii=False))
    print(f"[exit] code={report['exit_code']} ready_s={report.get('ready_s')}")
    failed = [check for check in checks if not check["pass"]]
    for check in failed:
        print(f"[FAIL] {check['check']}: {json.dumps(check['detail'], ensure_ascii=False)[:400]}")
    print(f"{len(checks) - len(failed)}/{len(checks)} checks passed")
    if failed:
        print("overall: FAIL — 排空阶段的行为不符合判据")
        return 1
    print("overall: PASS — SIGTERM 后已接纳请求全部完成，服务干净退出")
    return 0


def judge(report: dict) -> tuple[bool, list[dict]]:
    checks = []

    def add(name, ok, detail):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    responses = report["responses"]
    add("[排空] 每个客户端都拿到 200", len(responses) == REQUESTS
        and all(item.get("status") == 200 for item in responses), responses)
    dims = {item.get("dims") for item in responses}
    add("[排空] 返回的向量维度一致且非空", len(dims) == 1 and 0 not in dims, dims)
    add("[排空] 服务进程退出码为 0", report["exit_code"] == 0, report["exit_code"])
    tail = "\n".join(report["log_tail"])
    add("[排空] 日志记录了正常关闭",
        "Application shutdown complete" in tail and "Finished server process" in tail,
        report["log_tail"])
    return all(check["pass"] for check in checks), checks


def _write(path: str, report: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
                          encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
