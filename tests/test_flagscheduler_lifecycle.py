"""生命周期层：终态机、排队超期收割与全链路取消（v0.2.0）。

终态：completed / failed / timed_out / cancelled。真实时钟 + 极小 slo_ms
驱动超期；Blocking backend 制造"执行中"窗口验证 cancel-pending 语义。
"""
import asyncio
import json
import threading
import time
from pathlib import Path

from flagscheduler.backends import MockBackend
from flagscheduler.config import parse_config
from flagscheduler.contracts import Request
from flagscheduler.runtime import NodeRuntime

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/flagscheduler.mock.json"


def config(**overrides):
    data = json.loads(EXAMPLE.read_text())
    data.update(overrides)
    return parse_config(data)


def run(scenario):
    return asyncio.run(asyncio.wait_for(scenario(), timeout=10))


class Blocking(MockBackend):
    def __init__(self, binding):
        super().__init__(binding)
        self.entered = threading.Event()
        self.release = threading.Event()

    def execute(self, inputs):
        self.entered.set()
        if not self.release.wait(5):
            raise RuntimeError("test execution timeout")
        return super().execute(inputs)


def test_queue_deadline_expiry_records_timed_out_without_execution():
    async def scenario():
        node = NodeRuntime(config())
        await node.start()
        # mock 策略 max_wait_ms=5：等 200ms 远超等待窗口也不会 dispatch 的场景
        # 需要阻断执行——这里用"未达等待窗口 + 已过 deadline"构造：
        # deadline 1ms，sweep 在下一轮循环收割。
        node.submit(Request("late", "qwen-embed", "text", slo_ms=0.001))
        await asyncio.sleep(0.2)
        record = node.result("late")
        assert record["status"] == "timed_out"
        assert "deadline" in record["detail"]
        assert node.snapshot()["timed_out"] == 1
        assert node.snapshot()["completed"] == 0
        await node.stop()
    run(scenario)


def test_timed_out_request_never_consumes_device_capacity():
    async def scenario():
        blocker = {}
        def factory(binding):
            backend = Blocking(binding)
            blocker[binding.id] = backend
            return backend
        node = NodeRuntime(config(), backend_factory=factory)
        await node.start()
        node.submit(Request("doomed", "qwen-embed", "text", slo_ms=0.001))
        await asyncio.sleep(0.2)
        assert node.result("doomed")["status"] == "timed_out"
        assert blocker["qwen-embed"].entered.is_set() is False  # 从未执行
        await node.stop()
    run(scenario)


def test_cancel_queued_request_is_immediate_and_isolated():
    async def scenario():
        node = NodeRuntime(config(), backend_factory=Blocking)
        await node.start()
        # 先填满第一批（max_batch_size=8）并阻塞在执行中，第 9 条必然排队
        batch = [node.submit(Request(f"b{i}", "qwen-embed", "text")) for i in range(8)]
        assert await asyncio.to_thread(node.backends["qwen-embed"].entered.wait, 2)
        queued = node.submit(Request("queued", "qwen-embed", "text"))
        assert node.snapshot()["active"] == 9
        verdict = node.cancel("queued")
        assert verdict["status"] == "cancelled"
        assert node.result("queued")["detail"] == "cancelled before dispatch"
        node.backends["qwen-embed"].release.set()
        for future in batch:
            assert (await future)["status"] == "completed"
        assert (await queued)["status"] == "cancelled"
        snapshot = node.snapshot()
        assert snapshot["cancelled"] == 1 and snapshot["completed"] == 8
        await node.stop()
    run(scenario)


def test_cancel_dispatched_request_discards_result_but_finishes_execution():
    async def scenario():
        node = NodeRuntime(config(), backend_factory=Blocking)
        await node.start()
        first = node.submit(Request("inflight", "qwen-embed", "text"))
        assert await asyncio.to_thread(node.backends["qwen-embed"].entered.wait, 2)
        verdict = node.cancel("inflight")
        assert verdict["status"] == "cancel_pending"
        node.backends["qwen-embed"].release.set()
        record = await first
        assert record["status"] == "cancelled"
        assert record["detail"] == "discarded after execution"
        assert "output" not in record  # 结果按约定丢弃
        assert node.snapshot()["cancelled"] == 1
        await node.stop()
    run(scenario)


def test_cancel_unknown_and_terminal_ids():
    async def scenario():
        node = NodeRuntime(config())
        await node.start()
        try:
            node.cancel("ghost")
            raise AssertionError("expected ValueError")
        except ValueError:
            pass
        done = node.submit(Request("done", "qwen-embed", "text"))
        await done
        verdict = node.cancel("done")
        assert verdict == {"schema_version": 1, "request_id": "done",
                           "status": "completed", "detail": "already terminal"}
        await node.stop()
    run(scenario)


def test_terminal_records_carry_stage_timing():
    async def scenario():
        node = NodeRuntime(config(), backend_factory=Blocking)
        await node.start()
        future = node.submit(Request("r", "qwen-embed", "text"))
        assert await asyncio.to_thread(node.backends["qwen-embed"].entered.wait, 2)
        node.backends["qwen-embed"].release.set()
        record = await future
        assert record["status"] == "completed"
        assert 0.0 <= record["queue_ms"] <= record["elapsed_ms"]
        assert record["execution_ms"] >= 0.0
        await node.stop()
    run(scenario)


def test_client_future_cancellation_still_does_not_change_state():
    async def scenario():
        node = NodeRuntime(config())
        await node.start()
        future = node.submit(Request("disconnect", "qwen-embed", "text"))
        future.cancel()
        await node.stop()
        assert node.result("disconnect")["status"] == "completed"
    run(scenario)


def test_stop_drains_even_past_deadline():
    async def scenario():
        # 冻结时钟：deadline 永不过期（相对时钟），请求确定性地留在队列，
        # stop() 进入排空阶段后不收割，flush 正常派发执行。
        frozen = time.monotonic_ns()
        node = NodeRuntime(config(), clock=lambda: frozen)
        await node.start()
        future = node.submit(Request("drain", "qwen-embed", "text", slo_ms=0.001))
        await asyncio.sleep(0.05)
        assert node.snapshot()["active"] == 1  # 冻结时钟下 sweep 永不收割
        await node.stop()
        assert (await future)["status"] == "completed"  # 排空阶段不收割
    run(scenario)
