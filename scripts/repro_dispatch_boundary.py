#!/usr/bin/env python3
"""派发边界缺陷：复现 / 修复验收脚本（三态自判定，仅标准库）。

缺陷：首批执行阻塞期间，后续批次已被组批器取出；其中被取消或已过期的请求
在修复前仍会被提交给后端——终态看起来正确（cancelled / timed_out），
但设备实际上执行了它。

判据是**后端实际收到的请求 ID**，不是请求的最终状态。

判定（对齐 CASE-TEMPLATE §2 规则 3 的三态口径）：
  overall: PASS  / 退出码 0 = 缺陷不存在：被取消/过期的已选中请求从未到达后端
  overall: FAIL  / 退出码 1 = 缺陷复现：后端实际收到了被取消或已过期的请求
  overall: ERROR / 退出码 2 = 无法下判定（环境不满足，或撞到另一个问题）

用法：python scripts/repro_dispatch_boundary.py [--verbose]
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys
import threading

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/flagscheduler.mock.json"
IDS = [f"r{i:02d}" for i in range(16)]  # mock 策略 max_batch_size=8 → 两批各 8 条


class ManualClock:
    def __init__(self, start_ns: int = 1_000_000_000) -> None:
        self.now = start_ns

    def __call__(self) -> int:
        return self.now

    def advance_ms(self, ms: float) -> None:
        self.now += int(ms * 1e6)


def make_backend_cls():
    from flagscheduler.backends import MockBackend

    class Gated(MockBackend):
        """记录每次 execute 实际收到的请求 ID；第一批阻塞到 release 被置位。"""

        def __init__(self, binding):
            super().__init__(binding)
            self.received = []
            self.entered = threading.Event()
            self.release = threading.Event()

        def execute(self, inputs):
            self.received.append([item.request_id for item in inputs])
            if len(self.received) == 1:
                self.entered.set()
                if not self.release.wait(10):
                    raise RuntimeError("gate was never released")
            return super().execute(inputs)

    return Gated


async def scenario(case: str) -> dict:
    """跑一个场景，返回后端实际收到的 ID 与各请求终态。"""
    from flagscheduler.config import parse_config
    from flagscheduler.contracts import Request
    from flagscheduler.runtime import NodeRuntime

    clock = ManualClock()
    made = {}

    def factory(binding):
        made[binding.id] = make_backend_cls()(binding)
        return made[binding.id]

    node = NodeRuntime(parse_config(json.loads(EXAMPLE.read_text())),
                       backend_factory=factory, clock=clock)
    await node.start()
    try:
        if case == "cancel":
            futures = [node.submit(Request(rid, "qwen-embed", "text")) for rid in IDS]
            victim = "r10"
        else:
            futures = [node.submit(Request(rid, "qwen-embed", "text",
                                            slo_ms=100 if rid == "r12" else None)) for rid in IDS]
            victim = "r12"
        backend = made["qwen-embed"]
        if not await asyncio.to_thread(backend.entered.wait, 5):
            raise RuntimeError("first batch never reached the backend")
        if case == "cancel":
            node.cancel(victim)
        else:
            clock.advance_ms(500)  # 第一批仍在执行；victim 的期限已过
        backend.release.set()
        results = await asyncio.gather(*futures)
        return {"case": case, "victim": victim,
                "backend_received": backend.received,
                "victim_status": results[IDS.index(victim)]["status"],
                "all_terminal": all(r["status"] in ("completed", "cancelled", "timed_out", "failed")
                                    for r in results)}
    finally:
        await node.stop()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    checks = []
    try:
        for case in ("cancel", "deadline"):
            observed = asyncio.run(asyncio.wait_for(scenario(case), timeout=30))
            if args.verbose:
                print(json.dumps(observed, ensure_ascii=False))
            reached = [rid for call in observed["backend_received"] for rid in call]
            expected_status = "cancelled" if case == "cancel" else "timed_out"
            checks.append({
                "case": case, "victim": observed["victim"],
                "expected_status": expected_status,
                "victim_status": observed["victim_status"],
                "backend_received_victim": observed["victim"] in reached,
                "backend_calls": len(observed["backend_received"]),
                "pass": (observed["victim_status"] == expected_status
                         and observed["victim"] not in reached
                         and observed["all_terminal"]),
            })
    except Exception as exc:  # noqa: BLE001 - 任何无法完成判定的异常都归 ERROR
        print(f"overall: ERROR — 无法下判定: {type(exc).__name__}: {exc}")
        return 2
    for check in checks:
        print(f"[{case_label(check)}] {check['case']}: victim={check['victim']} "
              f"status={check['victim_status']} (expected {check['expected_status']}), "
              f"backend_received_victim={check['backend_received_victim']}, "
              f"backend_calls={check['backend_calls']}")
    if all(check["pass"] for check in checks):
        print("overall: PASS — 被取消/过期的已选中请求从未到达后端")
        return 0
    print("overall: FAIL — 后端实际收到了被取消或已过期的请求（缺陷复现）")
    return 1


def case_label(check: dict) -> str:
    return "PASS" if check["pass"] else "FAIL"


if __name__ == "__main__":
    sys.exit(main())
