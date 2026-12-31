#!/usr/bin/env python3
"""生命周期真机核对：取消 / 超期 / 排空（真实 vLLM 引擎，昇腾 NPU）。

四个场景共用同一个 `NodeRuntime`（`vllm-engine` 后端，`max_inflight=1`），按顺序执行：

A. 排队超期：一条请求占住唯一的引擎名额，第二条带短 `slo_ms` 的请求在等待中过期，
   必须记为 `timed_out`，且**从未到达引擎**；名额释放后第三条正常完成。
B. 已提交取消：占住名额的请求被取消，后端向引擎发出中止请求（`abort_requested=True`），
   请求记为 `cancelled`；名额随后被下一条请求复用并完成。
C. 派发前取消：另一条已排队（尚未提交）的请求被取消，立即记为 `cancelled`，
   引擎的选中记录里不能出现它。
D. 排空：有请求在途时调用 `stop()`，该请求照常执行到终态，运行时随后关闭。

判据取自运行时记录与**引擎核心写回的选中记录**（不是外层队列顺序）：被取消或过期的
请求只要出现在选中记录里，就说明它真的被设备执行了，判 FAIL。

三态：overall: PASS / 0，FAIL / 1，ERROR / 2（无法下判定：引擎起不来、模型缺失等）。

用法（容器内，映射一张空闲 davinci 卡，`unset VLLM_PLUGINS`）：
    python scripts/npu_lifecycle_check.py --model /models/Qwen3-Embedding-0.6B \
        --expect-version 0.20.2+empty --output /work/.tmp/lifecycle.json
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODEL = "Qwen/Qwen3-Embedding-0.6B"
LONG_WORDS = 1800   # 占住名额的长请求（模型上限 2048）
SHORT_WORDS = 20
WAIT_S = 120.0      # 等待某个阶段出现的上限


def repo_anchor() -> dict:
    def git(*args):
        try:
            return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True,
                                  text=True, timeout=15).stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            return None
    return {"path": str(ROOT), "commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain"))}


def node_config(model_path: str, expect_version: str, trace_dir: Path) -> dict:
    return {
        "schema_version": 1, "max_pending": 16, "result_history": 64,
        "bindings": [{
            "id": "embedding", "model": MODEL, "backend": "vllm-engine",
            "options": {
                "model_path": model_path, "max_inflight": 1,
                "expect_version": expect_version, "trace_dir": str(trace_dir),
                "llm_options": {
                    "scheduler_cls": "flagscheduler.integrations.vllm_scheduler.FlagScheduler",
                    "scheduling_policy": "priority", "max_model_len": 2048,
                    "max_num_seqs": 8, "max_num_batched_tokens": 4096,
                    "enable_prefix_caching": False, "enforce_eager": True,
                    "gpu_memory_utilization": 0.3}},
            "policy": {"policy_version": "lifecycle", "bucket_upper_bounds": [64, 512, 2048],
                       "max_batch_size": 8, "max_total_tokens": 4096, "max_wait_ms": 0.0}}]}


def text(words: int, tag: str) -> str:
    return tag + " " + " ".join(["token"] * words)


_STAGE_BY_EVENT = {
    "request_accepted": "queued",
    "batch_selected": "selected",
    "batch_dispatched": "submitted",
    "request_finished": "finished",
}


class StageWatcher:
    """订阅 NodeRuntime 事件总线，用 asyncio.Event 同步请求阶段流转（避免轮询漏过瞬态）。"""

    def __init__(self, event_bus) -> None:
        self._bus = event_bus
        self._history: dict[str, list[dict]] = {}
        self._statuses: dict[str, str] = {}
        self._waiters: list[tuple] = []
        self._bus.subscribe(self._on_event)

    def close(self) -> None:
        self._bus.unsubscribe(self._on_event)

    def _on_event(self, event: dict) -> None:
        kind = event.get("kind")
        stage = _STAGE_BY_EVENT.get(kind)
        if stage is None:
            return
        rids = [event["request_id"]] if "request_id" in event else list(event.get("request_ids", ()))
        for rid in rids:
            record = {"seq": event.get("seq"), "kind": kind, "stage": stage}
            if kind == "request_finished":
                record["status"] = event.get("status")
                self._statuses[rid] = event["status"]
            self._history.setdefault(rid, []).append(record)
        self._notify()

    def _notify(self) -> None:
        pending = []
        for waiter in self._waiters:
            pred, ev = waiter
            if pred():
                ev.set()
            else:
                pending.append(waiter)
        self._waiters = pending

    def stages_seen(self, request_id: str) -> list[str]:
        return [item["stage"] for item in self._history.get(request_id, ())]

    def events_for(self, request_id: str) -> list[dict]:
        return list(self._history.get(request_id, ()))

    def snapshot(self) -> dict[str, list[dict]]:
        return {rid: list(items) for rid, items in self._history.items()}

    async def wait_event(self, predicate, *, timeout: float = WAIT_S) -> None:
        if predicate():
            return
        ev = asyncio.Event()
        self._waiters.append((predicate, ev))
        try:
            await asyncio.wait_for(ev.wait(), timeout=timeout)
        finally:
            self._waiters = [w for w in self._waiters if w[1] is not ev]

    async def wait_stage(self, request_id: str, expected: str | tuple[str, ...],
                         *, timeout: float = WAIT_S) -> str:
        targets = (expected,) if isinstance(expected, str) else tuple(expected)
        await self.wait_event(
            lambda: any(s in targets or s == "finished" for s in self.stages_seen(request_id)),
            timeout=timeout,
        )
        seen = self.stages_seen(request_id)
        for s in seen:
            if s in targets:
                return s
        raise AssertionError(
            f"{request_id} 未出现阶段 {targets}（实际流转 {seen}，终态 {self._statuses.get(request_id)}）"
        )

    async def wait_status(self, request_id: str, expected: str,
                          *, timeout: float = WAIT_S) -> str:
        await self.wait_event(lambda: request_id in self._statuses, timeout=timeout)
        actual = self._statuses[request_id]
        if actual != expected:
            raise AssertionError(
                f"{request_id} 终态为 {actual}（期望 {expected}，流转 {self.stages_seen(request_id)}）"
            )
        return actual


def selected_ids(backend) -> list[str]:
    return [item["request_id"] for step in backend.engine_selection()
            for item in step["admitted"]]


async def run(model_path: str, expect_version: str, trace_dir: Path) -> dict:
    from flagscheduler.config import parse_config
    from flagscheduler.contracts import Request
    from flagscheduler.runtime import NodeRuntime

    node = NodeRuntime(parse_config(node_config(model_path, expect_version, trace_dir)))
    backend = node.backends["embedding"]
    watcher = StageWatcher(node.events)
    results: dict = {}
    try:
        await node.start()

        # —— A. 排队超期 ——
        hold = node.submit(Request("hold-1", "embedding", text(LONG_WORDS, "hold")))
        await watcher.wait_stage("hold-1", "submitted")
        late = node.submit(Request("expire-1", "embedding", text(SHORT_WORDS, "late"), slo_ms=100))
        await watcher.wait_stage("expire-1", ("queued", "selected"))
        await watcher.wait_status("expire-1", "timed_out", timeout=30)
        held = await asyncio.wait_for(hold, WAIT_S)
        after = node.submit(Request("after-expiry", "embedding", text(SHORT_WORDS, "after")))
        results["queue_expiry"] = {
            "hold": held["status"],
            "expired": node.result("expire-1"),
            "after": (await asyncio.wait_for(after, WAIT_S))["status"]}

        # —— B. 已提交取消：引擎中止 + 名额复用 ——
        victim = node.submit(Request("abort-1", "embedding", text(LONG_WORDS, "abort")))
        await watcher.wait_stage("abort-1", "submitted")
        verdict = node.cancel("abort-1")
        aborted = await asyncio.wait_for(victim, WAIT_S)
        reuse = node.submit(Request("after-abort", "embedding", text(SHORT_WORDS, "reuse")))
        reused = await asyncio.wait_for(reuse, WAIT_S)
        results["submitted_cancel"] = {"cancel": verdict, "record": aborted,
                                       "after": reused["status"]}

        # —— C. 派发前取消：不得到达引擎 ——
        hold2 = node.submit(Request("hold-2", "embedding", text(LONG_WORDS, "hold2")))
        await watcher.wait_stage("hold-2", "submitted")
        queued = node.submit(Request("cancel-1", "embedding", text(SHORT_WORDS, "cancel")))
        # 用事件同步等待 batch_selected，避免轮询漏过瞬态 selected 窗口；
        # 若已直接进入 submitted/finished 则立即失败并报告实际流转。
        await watcher.wait_stage("cancel-1", "selected")
        before = node.stage("cancel-1")
        assert before == "selected", (
            f"cancel-1 取消前阶段为 {before}（流转 {watcher.stages_seen('cancel-1')}）"
        )
        verdict = node.cancel("cancel-1")
        record = node.result("cancel-1")
        held2 = await asyncio.wait_for(hold2, WAIT_S)
        results["pre_submit_cancel"] = {"stage_before_cancel": before, "cancel": verdict,
                                        "record": record, "hold": held2["status"]}

        # —— D. 排空：有在途请求时 stop() ——
        inflight = node.submit(Request("drain-1", "embedding", text(LONG_WORDS, "drain")))
        await watcher.wait_stage("drain-1", "submitted")
        started = time.monotonic()
        await node.stop()
        drained = await asyncio.wait_for(inflight, WAIT_S)
        results["drain"] = {"record": drained, "state": node.snapshot()["state"],
                            "stop_ms": round((time.monotonic() - started) * 1000, 1)}
        results["stage_trace"] = watcher.snapshot()
        results["engine_selection"] = {"steps": [[item["request_id"] for item in step["admitted"]]
                                                 for step in backend.engine_selection()],
                                       "selected_ids": selected_ids(backend)}
    finally:
        watcher.close()
        if node.snapshot()["state"] != "closed":
            await node.stop()
    return results


def judge(results: dict) -> tuple[bool, list[dict]]:
    checks = []

    def add(name, ok, detail):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    selected = results["engine_selection"]["selected_ids"]

    expiry = results["queue_expiry"]
    add("[A] 占位请求完成", expiry["hold"] == "completed", expiry["hold"])
    add("[A] 等待中的请求按期超期（timed_out）", expiry["expired"]["status"] == "timed_out",
        expiry["expired"])
    add("[A] 超期请求从未到达引擎", "expire-1" not in selected, selected)
    add("[A] 名额释放后的请求完成", expiry["after"] == "completed", expiry["after"])

    cancel = results["submitted_cancel"]
    add("[B] 取消已提交请求时向引擎发出中止", cancel["cancel"].get("abort_requested") is True,
        cancel["cancel"])
    add("[B] 已提交请求记为 cancelled（结果丢弃）",
        cancel["record"]["status"] == "cancelled" and cancel["record"].get("detail") ==
        "aborted by backend after cancel; result discarded", cancel["record"])
    add("[B] 中止后名额被下一条请求复用", cancel["after"] == "completed", cancel["after"])

    pre = results["pre_submit_cancel"]
    expected = {"queued": "cancelled before dispatch",
                "selected": "cancelled after batcher selection, before backend submission"}
    add("[C] 在 selected 阶段取消：立即生效且写明未提交",
        pre["stage_before_cancel"] == "selected" and pre["cancel"]["status"] == "cancelled"
        and pre["record"].get("detail") == expected["selected"],
        {"cancel": pre["cancel"], "record": pre["record"], "stage": pre["stage_before_cancel"]})
    add("[C] 被取消的请求从未到达引擎", "cancel-1" not in selected, selected)
    add("[C] 占位请求不受影响", pre["hold"] == "completed", pre["hold"])

    drain = results["drain"]
    add("[D] 排空时在途请求执行到终态", drain["record"]["status"] == "completed", drain["record"])
    add("[D] 排空后运行时关闭", drain["state"] == "closed", drain["state"])

    key = {"expire-1", "abort-1", "cancel-1", "hold-1", "after-expiry", "after-abort",
           "hold-2", "drain-1"}
    add("[合计] 引擎选中记录里的请求都在本场景集合内", set(selected) <= key, selected)
    return all(check["pass"] for check in checks), checks


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Lifecycle check on a real engine: "
                                                 "cancel / deadline / drain")
    parser.add_argument("--model", required=True, help="local embedding weights directory")
    parser.add_argument("--expect-version", required=True,
                        help="exact vLLM distribution version (e.g. 0.20.2+empty)")
    parser.add_argument("--output", help="write the evidence JSON here")
    args = parser.parse_args(argv)
    report = {"schema": "flagscheduler.lifecycle-check/v1", "kind": "real-engine",
              "executed_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
              "python": platform.python_version(), "repo": repo_anchor(),
              "model": args.model, "expect_version": args.expect_version}
    try:
        trace_dir = Path(tempfile.mkdtemp(prefix="flagscheduler-lifecycle-"))
        report["trace_dir"] = str(trace_dir)
        results = asyncio.run(asyncio.wait_for(run(args.model, args.expect_version, trace_dir),
                                               timeout=1200))
        report.update(results)
        passed, checks = judge(results)
        report["checks"] = checks
    except Exception as exc:  # noqa: BLE001 - 任何无法完成判定的异常都归 ERROR
        report["error"] = {"type": type(exc).__name__, "message": str(exc)[:2000]}
        if args.output:
            _write(args.output, report)
        print(f"overall: ERROR — 无法下判定: {type(exc).__name__}: {str(exc)[:400]}")
        return 2
    if args.output:
        _write(args.output, report)
    for key in ("queue_expiry", "submitted_cancel", "pre_submit_cancel", "drain"):
        print(f"[{key}] {json.dumps(report[key], ensure_ascii=False)[:400]}")
    print(f"[engine] selected={report['engine_selection']['selected_ids']}")
    failed = [check for check in report["checks"] if not check["pass"]]
    for check in failed:
        print(f"[FAIL] {check['check']}: {json.dumps(check['detail'], ensure_ascii=False)[:400]}")
    print(f"{len(report['checks']) - len(failed)}/{len(report['checks'])} checks passed")
    if failed:
        print("overall: FAIL — 取消/超期/排空的行为不符合判据")
        return 1
    print("overall: PASS — 取消、超期与排空均按派发边界语义执行，无请求被误执行")
    return 0


def _write(path, report) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
                          encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
