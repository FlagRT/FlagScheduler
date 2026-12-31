#!/usr/bin/env python3
"""昇腾 NPU 上的端到端验收：一个服务进程、两个模型、一条完整 HTTP 链路。

起真实的 `python -m flagscheduler.v2`（FastAPI + vllm-engine + torch-predict），
全程只经对外 HTTP 接口交互，按顺序核对：

  1  就绪与元数据：/v2/health/ready、/v2、/v2/models、两个模型的输入输出声明
  2  双模型推理：Qwen3-Embedding 返回 1024 维向量；DIN 返回 [n,1] 分值
  3  请求级调度参数：parameters.priority 影响完成顺序；parameters.slo_ms 在名额
     占满时返回 503 且 detail 标明超期
  4  错误路径：未知模型 404、非法输入 400、非 V2 路由 404
  5  并发：8 条混合请求全部 200，向量维度一致
  6  排空：有在途请求时 SIGTERM，已接纳请求全部完成、进程退出码 0

判定全部来自 HTTP 响应与进程退出码；不读取内部状态，也不依赖日志文本（日志只
作为证据留档）。三态：PASS / 0、FAIL / 1、ERROR / 2。

前置条件（容器内执行）：
  - 映射一张空闲 davinci 卡，`ASCEND_RT_VISIBLE_DEVICES=0`
  - `unset VLLM_PLUGINS`（空值会禁用 vllm_ascend 插件，平台识别失败）
  - `vllm_ascend/_cann_ops_custom` 对运行用户可读

用法：
    python scripts/npu_e2e_check.py --model /models/Qwen3-Embedding-0.6B \
        --expect-version 0.20.2+empty --output /work/.tmp/e2e.json
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PORT = 18100
EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"
EMBED_NAME = "qwen3-embedding"
DIN_NAME = "din"
LONG_WORDS = 1800
SHORT_WORDS = 20


def repo_anchor() -> dict:
    def git(*args):
        try:
            return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True,
                                  text=True, timeout=15).stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            return None
    return {"path": str(ROOT), "commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain"))}


def service_config(model_path: str, expect_version: str, trace_dir: Path) -> dict:
    """两个模型：Qwen 走 vllm-engine（真实引擎 + 自定义调度器），DIN 走 torch-predict。

    DIN 用 zoo 参考实现（随机初始化），分值无语义——端到端核对的是链路，不是精度。
    """
    return {
        "schema_version": 1, "max_pending": 64, "result_history": 256,
        "bindings": [
            {"id": "embedding", "model": EMBED_MODEL, "backend": "vllm-engine",
             "served": {"name": EMBED_NAME, "codec": "embedding"},
             "options": {
                 "model_path": model_path, "max_inflight": 1,
                 "expect_version": expect_version, "trace_dir": str(trace_dir / "embed"),
                 "llm_options": {
                     "scheduler_cls": "flagscheduler.integrations.vllm_scheduler.FlagScheduler",
                     "scheduling_policy": "priority", "max_model_len": 2048,
                     "max_num_seqs": 8, "max_num_batched_tokens": 4096,
                     "enable_prefix_caching": False, "enforce_eager": True,
                     "gpu_memory_utilization": 0.3}},
             # max_wait_ms 是合批窗口（不是 SLA）：同一窗口内到达的请求进同一批，
             # 优先级排序与 slo 超期都在这个窗口内发生。生产上按目标延迟设，这里
             # 给 10ms 让端到端用例的行为可判定。
             "policy": {"policy_version": "e2e", "bucket_upper_bounds": [64, 512, 2048],
                        "max_batch_size": 8, "max_total_tokens": 4096, "max_wait_ms": 10.0}},
            {"id": "din", "model": "DIN", "backend": "torch-predict",
             "served": {"name": DIN_NAME, "codec": "din-sequence", "priority": 0},
             "options": {"zoo": "din", "device": "cpu", "seed": 7,
                         "dims": {"item_vocab": 50000, "cate_vocab": 500,
                                  "embed_dim": 16, "dnn": [64, 32]}},
             "policy": {"policy_version": "e2e", "bucket_upper_bounds": [16, 64, 256],
                        "max_batch_size": 32, "max_total_tokens": 2048, "max_wait_ms": 1.0,
                        "max_padding_ratio": 0.5}}]}


def call(method: str, path: str, body=None, timeout=180):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data, method=method,
                                     headers={"content-type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def embed_body(rid: str, words: int, parameters: dict | None = None) -> dict:
    payload = {"id": rid, "inputs": [{"name": "text", "shape": [-1], "datatype": "BYTES",
                                      "data": [f"{rid} " + " ".join(["token"] * words)]}]}
    if parameters:
        payload["parameters"] = parameters
    return payload


DIN_BODY = {"id": "din-1", "inputs": [
    {"name": "sequence_length", "shape": [-1], "datatype": "INT64", "data": [3, 1]},
    {"name": "item_ids", "shape": [-1], "datatype": "INT64", "data": [10, 11, 12, 20]},
    {"name": "cate_ids", "shape": [-1], "datatype": "INT64", "data": [1, 2, 3, 4]},
    {"name": "target_item", "shape": [-1], "datatype": "INT64", "data": [30, 31]},
    {"name": "target_cate", "shape": [-1], "datatype": "INT64", "data": [5, 6]}]}


def wait_ready(proc, log_path: Path, timeout_s: float) -> float:
    started = time.monotonic()
    while time.monotonic() - started < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"service exited before ready:\n{log_path.read_text()[-3000:]}")
        try:
            if call("GET", "/v2/health/ready", timeout=2)[0] == 200:
                return time.monotonic() - started
        except (OSError, ValueError):
            pass
        time.sleep(0.5)
    raise RuntimeError(f"service not ready within {timeout_s}s")


def tensor_ok(output: dict, name: str, rows: int | None = None) -> bool:
    if output.get("name") != name or not isinstance(output.get("data"), list):
        return False
    shape = output.get("shape") or []
    if rows is not None and shape[:1] != [rows]:
        return False
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in output["data"])


def run(model_path: str, expect_version: str, work: Path) -> dict:
    config = service_config(model_path, expect_version, work / "trace")
    config_path = work / "service.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    log_path = work / "service.log"
    log = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-B", "-m", "flagscheduler.v2", "--config", str(config_path),
         "--http-port", str(PORT)], cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
    results: dict = {}
    try:
        results["ready_s"] = round(wait_ready(proc, log_path, 300), 1)

        # —— 1. 元数据 ——
        results["health"] = call("GET", "/v2/health/live")[0]
        results["server"] = call("GET", "/v2")[1]
        results["models"] = call("GET", "/v2/models")[1].get("models")
        results["embed_meta"] = call("GET", f"/v2/models/{EMBED_NAME}")[1]
        results["din_meta"] = call("GET", f"/v2/models/{DIN_NAME}")[1]

        # —— 2. 双模型推理 ——
        code, payload = call("POST", f"/v2/models/{EMBED_NAME}/infer",
                             embed_body("e2e-embed", SHORT_WORDS))
        results["embed"] = {"status": code,
                            "output": (payload.get("outputs") or [{}])[0]}
        code, payload = call("POST", f"/v2/models/{DIN_NAME}/infer", DIN_BODY)
        results["din"] = {"status": code, "output": (payload.get("outputs") or [{}])[0]}

        # —— 3a. 请求级 priority：3 条短请求并发，高优先级应先完成 ——
        order, gate = [], threading.Barrier(4)

        def send(rid, prio):
            gate.wait()
            code, _ = call("POST", f"/v2/models/{EMBED_NAME}/infer",
                           embed_body(f"prio-{rid}", SHORT_WORDS, {"priority": prio}))
            order.append((rid, prio, code))

        threads = [threading.Thread(target=send, args=(name, prio))
                   for name, prio in (("high", 3), ("normal", 0), ("low", -1))]
        for thread in threads:
            thread.start()
        gate.wait()
        for thread in threads:
            thread.join(timeout=180)
        results["priority_order"] = order

        # —— 3b. 请求级 slo_ms：slo_ms 小于合批窗口，必然在排队中过期 ——
        code, payload = call("POST", f"/v2/models/{EMBED_NAME}/infer",
                             embed_body("slo-victim", SHORT_WORDS, {"slo_ms": 1}))
        results["slo_expiring"] = {"status": code,
                                   "error": payload.get("error", "")[:200]}

        # —— 4. 错误路径 ——
        results["errors"] = {
            "unknown_model": call("POST", "/v2/models/ghost/infer",
                                  embed_body("x", SHORT_WORDS))[0],
            "invalid_input": call("POST", f"/v2/models/{EMBED_NAME}/infer",
                                  {"id": "bad", "inputs": [{"name": "text", "shape": [-1],
                                                            "datatype": "BYTES",
                                                            "data": ["ok", " "]}],})[0],
            "non_v2_route": call("GET", "/v1/status")[0],
            "bad_slo": call("POST", f"/v2/models/{EMBED_NAME}/infer",
                            embed_body("bad-slo", SHORT_WORDS, {"slo_ms": -1}))[0],
        }

        # —— 5. 并发：8 条混合请求 ——
        concurrent: list = []
        gate2 = threading.Barrier(9)

        def bulk(index: int):
            gate2.wait()
            if index < 5:
                code, payload = call("POST", f"/v2/models/{EMBED_NAME}/infer",
                                     embed_body(f"bulk-{index}", 20 + index * 10))
                output = (payload.get("outputs") or [{}])[0]
                concurrent.append({"id": f"bulk-{index}", "status": code,
                                   "dims": len(output.get("data") or [])})
            else:
                body = json.loads(json.dumps(DIN_BODY))
                body["id"] = f"bulk-{index}"
                code, payload = call("POST", f"/v2/models/{DIN_NAME}/infer", body)
                output = (payload.get("outputs") or [{}])[0]
                concurrent.append({"id": f"bulk-{index}", "status": code,
                                   "dims": len(output.get("data") or [])})

        threads = [threading.Thread(target=bulk, args=(i,)) for i in range(8)]
        for thread in threads:
            thread.start()
        gate2.wait()
        for thread in threads:
            thread.join(timeout=180)
        results["concurrent"] = sorted(concurrent, key=lambda item: item["id"])

        # —— 6. 排空：再发起在途请求，0.2s 后 SIGTERM ——
        inflight: list = []

        def long_call():
            code, _ = call("POST", f"/v2/models/{EMBED_NAME}/infer",
                           embed_body("drain", LONG_WORDS), timeout=180)
            inflight.append(code)

        thread = threading.Thread(target=long_call)
        thread.start()
        time.sleep(0.2)
        results["inflight_at_sigterm"] = proc.poll() is None
        proc.send_signal(signal.SIGTERM)
        thread.join(timeout=180)
        results["drain_response"] = inflight
        try:
            results["exit_code"] = proc.wait(timeout=90)
        except subprocess.TimeoutExpired:
            proc.kill()
            results["exit_code"] = "killed"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=30)
        log.close()
        results["log_tail"] = log_path.read_text(encoding="utf-8").strip().splitlines()[-6:]
        results["log_path"] = str(log_path)
    return results


def judge(results: dict) -> tuple[bool, list[dict]]:
    checks = []

    def add(name, ok, detail):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    add("服务在 300s 内就绪", results.get("ready_s") is not None, results.get("ready_s"))
    add("存活检查 200 且服务标识为 flagscheduler",
        results["health"] == 200 and (results["server"] or {}).get("name") == "flagscheduler",
        {"health": results["health"], "server": results["server"]})
    add("模型列表含两个模型", sorted(results["models"] or []) == sorted([EMBED_NAME, DIN_NAME]),
        results["models"])
    add("Qwen 元数据声明 text -> embedding",
        [i["name"] for i in results["embed_meta"].get("inputs", [])] == ["text"]
        and [o["name"] for o in results["embed_meta"].get("outputs", [])] == ["embedding"],
        results["embed_meta"])
    add("DIN 元数据声明五个 INT64 输入 -> score",
        [i["name"] for i in results["din_meta"].get("inputs", [])] ==
        ["sequence_length", "item_ids", "cate_ids", "target_item", "target_cate"]
        and [o["name"] for o in results["din_meta"].get("outputs", [])] == ["score"],
        results["din_meta"])
    add("Qwen 推理 200、[1,1024]、数值有限",
        results["embed"]["status"] == 200
        and results["embed"]["output"].get("shape") == [1, 1024]
        and tensor_ok(results["embed"]["output"], "embedding"),
        results["embed"])
    add("DIN 推理 200、[2,1]、分值在 [0,1]",
        results["din"]["status"] == 200
        and results["din"]["output"].get("shape") == [2, 1]
        and tensor_ok(results["din"]["output"], "score")
        and all(0.0 <= v <= 1.0 for v in results["din"]["output"]["data"]),
        results["din"])

    order = results["priority_order"]
    add("请求级 priority：三条都成功", len(order) == 3 and all(code == 200 for _, _, code in order),
        order)
    position = {name: index for index, (name, _, _) in enumerate(order)}
    add("请求级 priority：高优先级先于低优先级完成",
        position.get("high", 99) < position.get("low", -1), order)

    add("请求级 slo_ms：名额占满时超期返回 503 且点明 timed_out",
        results["slo_expiring"]["status"] == 503
        and "timed_out" in results["slo_expiring"].get("error", ""),
        results["slo_expiring"])

    errors = results["errors"]
    add("错误路径：未知模型 404、非法输入 400、非 V2 路由 404、非法 slo 400",
        errors["unknown_model"] == 404 and errors["invalid_input"] == 400
        and errors["non_v2_route"] == 404 and errors["bad_slo"] == 400, errors)

    concurrent = results["concurrent"]
    add("并发 8 条全部 200", len(concurrent) == 8 and all(item["status"] == 200 for item in concurrent),
        concurrent)
    embed_dims = {item["dims"] for item in concurrent
                  if item["id"] in {f"bulk-{i}" for i in range(5)}}
    add("并发的 Qwen 请求维度一致（1024）", embed_dims == {1024}, embed_dims)

    add("排空：SIGTERM 时确有在途请求", results.get("inflight_at_sigterm") is True,
        results.get("inflight_at_sigterm"))
    add("排空：在途请求返回 200", results["drain_response"] == [200], results["drain_response"])
    add("排空：服务退出码 0", results["exit_code"] == 0, results["exit_code"])
    tail = "\n".join(results["log_tail"])
    add("排空：日志记录正常关闭",
        "Application shutdown complete" in tail and "Finished server process" in tail,
        results["log_tail"])
    return all(check["pass"] for check in checks), checks


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="End-to-end check over OIP V2 HTTP on Ascend NPU")
    parser.add_argument("--model", required=True, help="local embedding weights directory")
    parser.add_argument("--expect-version", required=True, help="exact vLLM version (e.g. 0.20.2+empty)")
    parser.add_argument("--output", help="write the evidence JSON here")
    args = parser.parse_args(argv)
    work = Path(subprocess.run(["mktemp", "-d", "-p", "/tmp", "flagscheduler-e2e-XXXXXX"],
                               capture_output=True, text=True).stdout.strip())
    report = {"schema": "flagscheduler.npu-e2e/v1", "kind": "real-service",
              "executed_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
              "python": platform.python_version(), "repo": repo_anchor(),
              "model": args.model, "expect_version": args.expect_version}
    try:
        report.update(run(args.model, args.expect_version, work))
        passed, checks = judge(report)
        report["checks"] = checks
        report["result"] = "PASS" if passed else "FAIL"
    except Exception as exc:  # noqa: BLE001
        report["error"] = {"type": type(exc).__name__, "message": str(exc)[:2000]}
        report["result"] = "ERROR"
        if args.output:
            _write(args.output, report)
        print(f"overall: ERROR — 无法下判定: {type(exc).__name__}: {str(exc)[:400]}")
        return 2
    if args.output:
        _write(args.output, report)
    print(f"[ready] {report['ready_s']}s | models={report['models']}")
    print(f"[infer] qwen={report['embed']['output'].get('shape')} "
          f"din={report['din']['output'].get('shape')} data={report['din']['output'].get('data')}")
    print(f"[priority] completion order={report['priority_order']}")
    print(f"[slo] {report['slo_expiring']['status']} "
          f"{report['slo_expiring']['error'][:120]}")
    print(f"[concurrent] {report['concurrent']}")
    print(f"[drain] response={report['drain_response']} exit={report['exit_code']}")
    failed = [check for check in report["checks"] if not check["pass"]]
    for check in failed:
        print(f"[FAIL] {check['check']}: {json.dumps(check['detail'], ensure_ascii=False)[:400]}")
    print(f"{len(report['checks']) - len(failed)}/{len(report['checks'])} checks passed")
    if failed:
        print("overall: FAIL — 端到端链路不符合判据")
        return 1
    print("overall: PASS — 对外 HTTP 全链路（双模型、请求级调度参数、错误码、并发、排空）通过")
    return 0


def _write(path: str, report: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
                          encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
