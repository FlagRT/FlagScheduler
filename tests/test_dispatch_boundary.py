"""派发边界：已接纳 → 组批器已选中 → 已提交后端（→ 引擎选中）。

构造方式：阻塞型后端把第一批卡在执行中（同步事件），此时后续批次已被组批器
取出、但尚未提交；期限由假时钟驱动。断言的是**后端实际收到的请求 ID**，
而不只是请求的最终状态——终态正确并不能证明后端没被调用。
"""
import asyncio
import json
from pathlib import Path
import threading

import pytest

from flagscheduler.backends import MockBackend
from flagscheduler.config import parse_config
from flagscheduler.contracts import Request, RequestAborted
from flagscheduler.runtime import (
    ABORTED_AFTER_CANCEL,
    CANCELLED_BEFORE_SUBMISSION,
    DISCARDED_AFTER_EXECUTION,
    EXPIRED_BEFORE_SUBMISSION,
    QUEUED,
    SELECTED,
    SUBMITTED,
    NodeRuntime,
)
from helpers import ManualClock

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/flagscheduler.mock.json"
IDS = [f"r{i:02d}" for i in range(16)]  # mock 策略 max_batch_size=8：两批各 8 条


def build(backend_cls, clock, *, engine_for=()):
    """backend_cls 用于指定 binding（缺省全部）；其余 binding 用 MockBackend。"""
    made = {}

    def factory(binding):
        cls = backend_cls if not engine_for or binding.id in engine_for else MockBackend
        made[binding.id] = cls(binding)
        return made[binding.id]

    return NodeRuntime(parse_config(json.loads(EXAMPLE.read_text())),
                       backend_factory=factory, clock=clock), made


def run(scenario):
    return asyncio.run(asyncio.wait_for(scenario(), timeout=10))


class Gated(MockBackend):
    """记录每次 execute 实际收到的 ID；第一批阻塞到 release 被置位。"""

    def __init__(self, binding):
        super().__init__(binding)
        self.received = []  # list[list[str]]：后端每次被调用时收到的请求 ID
        self.entered = threading.Event()
        self.release = threading.Event()
        self.aborts = []

    def execute(self, inputs):
        self.received.append([item.request_id for item in inputs])
        if len(self.received) == 1:
            self.entered.set()
            if not self.release.wait(5):
                raise RuntimeError("test gate was never released")
        return super().execute(inputs)

    def abort(self, request_id):
        self.aborts.append(request_id)
        return True


async def first_batch_blocked(node, backend):
    futures = [node.submit(Request(rid, "qwen-embed", "text")) for rid in IDS]
    assert await asyncio.to_thread(backend.entered.wait, 2)
    return futures


def test_cancel_after_batcher_selection_never_reaches_backend():
    clock = ManualClock()

    async def scenario():
        node, made = build(Gated, clock)
        await node.start()
        backend = made["qwen-embed"]
        futures = await first_batch_blocked(node, backend)
        assert [node.stage(rid) for rid in IDS[:8]] == [SUBMITTED] * 8
        assert [node.stage(rid) for rid in IDS[8:]] == [SELECTED] * 8
        assert node.snapshot()["stages"] == {"queued": 0, "selected": 8, "submitted": 8}

        verdict = node.cancel("r10")
        assert verdict == {"schema_version": 1, "request_id": "r10", "status": "cancelled"}
        record = node.result("r10")
        assert record["status"] == "cancelled"
        assert record["detail"] == CANCELLED_BEFORE_SUBMISSION

        backend.release.set()
        results = await asyncio.gather(*futures)
        assert results[10]["status"] == "cancelled" and "output" not in results[10]
        assert all(r["status"] == "completed" for i, r in enumerate(results) if i != 10)
        # 后端实际收到的 ID：第二批不含 r10。
        assert backend.received == [IDS[:8], [rid for rid in IDS[8:] if rid != "r10"]]
        assert backend.aborts == []  # 未提交的取消不会触发中止钩子
        snapshot = node.snapshot()
        assert (snapshot["cancelled"], snapshot["completed"], snapshot["failed"]) == (1, 15, 0)
        assert snapshot["active"] == 0 and snapshot["stages"]["selected"] == 0
        await node.stop()
    run(scenario)


def test_whole_selected_batch_cancelled_means_no_backend_call_for_it():
    clock = ManualClock()

    async def scenario():
        node, made = build(Gated, clock)
        await node.start()
        backend = made["qwen-embed"]
        futures = await first_batch_blocked(node, backend)
        for rid in IDS[8:]:
            assert node.cancel(rid)["status"] == "cancelled"
        backend.release.set()
        results = await asyncio.gather(*futures)
        assert [r["status"] for r in results] == ["completed"] * 8 + ["cancelled"] * 8
        # 第二批整批被过滤：后端对它一次都没有被调用。
        assert backend.received == [IDS[:8]]
        assert node.snapshot()["recent_batches"][-1]["request_ids"] == IDS[:8]
        await node.stop()
    run(scenario)


def test_deadline_expiring_after_selection_never_reaches_backend():
    clock = ManualClock()

    async def scenario():
        node, made = build(Gated, clock)
        await node.start()
        backend = made["qwen-embed"]
        futures = [node.submit(Request(rid, "qwen-embed", "text",
                                       slo_ms=100 if rid == "r12" else None)) for rid in IDS]
        assert await asyncio.to_thread(backend.entered.wait, 2)
        clock.advance_ms(500)  # 第一批仍在执行；r12 的期限已过
        assert node.stage("r12") == SELECTED
        backend.release.set()
        results = await asyncio.gather(*futures)
        assert results[12]["status"] == "timed_out"
        assert results[12]["detail"] == EXPIRED_BEFORE_SUBMISSION
        assert backend.received[1] == [rid for rid in IDS[8:] if rid != "r12"]
        assert "r12" not in {rid for call in backend.received for rid in call}
        snapshot = node.snapshot()
        assert (snapshot["timed_out"], snapshot["completed"]) == (1, 15)
        await node.stop()
    run(scenario)


def test_selected_deadlines_wake_the_runtime_while_first_batch_still_blocks():
    clock = ManualClock()

    async def scenario():
        node, made = build(Gated, clock)
        await node.start()
        backend = made["qwen-embed"]
        deadlines = {"r00": 100, "r12": 200, "r14": 100}
        try:
            futures = [node.submit(Request(rid, "qwen-embed", "text", slo_ms=deadlines.get(rid)))
                       for rid in IDS]
            assert await asyncio.to_thread(backend.entered.wait, 2)
            assert node.stage("r12") == node.stage("r14") == SELECTED

            # Keep the backend blocked and leave the runtime's wake event untouched.
            clock.advance_ms(101)
            first = await asyncio.wait_for(asyncio.shield(futures[14]), 1)
            assert first["status"] == "timed_out" and first["detail"] == EXPIRED_BEFORE_SUBMISSION
            assert node.stage("r12") == SELECTED

            clock.advance_ms(100)
            second = await asyncio.wait_for(asyncio.shield(futures[12]), 1)
            assert second["status"] == "timed_out" and second["detail"] == EXPIRED_BEFORE_SUBMISSION
            assert node.stage("r00") == SUBMITTED and not futures[0].done()
            assert backend.received == [IDS[:8]]

            backend.release.set()
            results = await asyncio.gather(*futures)
            assert results[0]["status"] == "completed"
            assert backend.received[1] == [rid for rid in IDS[8:] if rid not in ("r12", "r14")]
        finally:
            backend.release.set()
            await node.stop()
    run(scenario)


def test_cancel_submitted_request_without_abort_hook_only_discards_result():
    class NoAbort(Gated):
        abort = None  # 后端不提供中止能力

    clock = ManualClock()

    async def scenario():
        node, made = build(NoAbort, clock)
        await node.start()
        backend = made["qwen-embed"]
        futures = await first_batch_blocked(node, backend)
        verdict = node.cancel("r03")
        assert verdict == {"schema_version": 1, "request_id": "r03",
                           "status": "cancel_pending", "abort_requested": False}
        assert node.stage("r03") == SUBMITTED  # 已提交：请求仍占着后端
        backend.release.set()
        results = await asyncio.gather(*futures)
        assert results[3]["status"] == "cancelled"
        assert results[3]["detail"] == DISCARDED_AFTER_EXECUTION
        assert "r03" in backend.received[0]  # 设备确实执行了它，只是结果被丢弃
        await node.stop()
    run(scenario)


def test_cancel_submitted_request_asks_abortable_backend_to_abort():
    clock = ManualClock()

    async def scenario():
        node, made = build(Gated, clock)
        await node.start()
        backend = made["qwen-embed"]
        futures = await first_batch_blocked(node, backend)
        verdict = node.cancel("r03")
        assert verdict["status"] == "cancel_pending" and verdict["abort_requested"] is True
        assert backend.aborts == ["r03"]
        backend.release.set()
        results = await asyncio.gather(*futures)
        # 同步后端无法撤回已在执行的工作：中止请求已发出，结果仍被丢弃。
        assert results[3]["status"] == "cancelled"
        assert results[3]["detail"] == DISCARDED_AFTER_EXECUTION
        await node.stop()
    run(scenario)


def test_client_disconnect_does_not_change_any_state():
    clock = ManualClock()

    async def scenario():
        node, made = build(Gated, clock)
        await node.start()
        backend = made["qwen-embed"]
        futures = await first_batch_blocked(node, backend)
        futures[9].cancel()  # 已选中、未提交：客户端放弃等待
        futures[1].cancel()  # 已提交：客户端放弃等待
        assert node.stage("r09") == SELECTED and node.stage("r01") == SUBMITTED
        backend.release.set()
        await asyncio.gather(*futures, return_exceptions=True)
        assert node.result("r09")["status"] == "completed"
        assert node.result("r01")["status"] == "completed"
        assert node.snapshot()["cancelled"] == 0
        await node.stop()
    run(scenario)


def test_drain_executes_selected_requests_even_past_their_deadline():
    clock = ManualClock()

    async def scenario():
        node, made = build(Gated, clock)
        await node.start()
        backend = made["qwen-embed"]
        futures = [node.submit(Request(rid, "qwen-embed", "text", slo_ms=50)) for rid in IDS]
        assert await asyncio.to_thread(backend.entered.wait, 2)
        clock.advance_ms(500)
        stopping = asyncio.create_task(node.stop())  # 进入排空阶段
        await asyncio.sleep(0.01)
        assert node.snapshot()["state"] == "draining"
        backend.release.set()
        await stopping
        # 排空阶段不做超期收割：已选中的第二批照常执行完成。
        assert [r["status"] for r in await asyncio.gather(*futures)] == ["completed"] * 16
        assert backend.received == [IDS[:8], IDS[8:]]
        assert node.snapshot()["timed_out"] == 0
    run(scenario)


def test_drain_still_honours_cancel_before_submission():
    clock = ManualClock()

    async def scenario():
        node, made = build(Gated, clock)
        await node.start()
        backend = made["qwen-embed"]
        futures = await first_batch_blocked(node, backend)
        stopping = asyncio.create_task(node.stop())
        await asyncio.sleep(0.01)
        assert node.snapshot()["state"] == "draining"
        assert node.cancel("r10")["status"] == "cancelled"
        backend.release.set()
        await stopping
        results = await asyncio.gather(*futures)
        assert results[10]["status"] == "cancelled"
        assert all(r["status"] == "completed" for i, r in enumerate(results) if i != 10)
        assert backend.received[1] == [rid for rid in IDS[8:] if rid != "r10"]
    run(scenario)


def test_lifecycle_events_distinguish_selection_from_submission():
    clock = ManualClock()

    async def scenario():
        node, made = build(Gated, clock)
        await node.start()
        backend = made["qwen-embed"]
        futures = await first_batch_blocked(node, backend)
        backend.release.set()
        await asyncio.gather(*futures)
        kinds = {}

        def remember(event, rid):
            kinds.setdefault(rid, []).append(event["kind"])

        for event in node.snapshot()["recent_events"]:
            if event["kind"] == "batch_selected":
                for rid in event["request_ids"]:
                    remember(event, rid)
            elif event["kind"] == "batch_dispatched":
                for rid in event["request_ids"]:
                    remember(event, rid)
            elif event["kind"] in ("request_accepted", "request_finished"):
                remember(event, event["request_id"])
        assert kinds["r00"] == ["request_accepted", "batch_selected",
                                "batch_dispatched", "request_finished"]
        assert kinds["r15"] == kinds["r00"]
        await node.stop()
    run(scenario)


class FakeEngine(MockBackend):
    """引擎型后端：请求作为并发候选逐个提交并挂起，由测试显式完成。"""

    def __init__(self, binding, max_inflight=4):
        super().__init__(binding)
        self.max_inflight = max_inflight
        self.submitted = []  # 后端实际收到的请求 ID，按提交顺序
        self.futures = {}
        self.aborts = []

    async def submit(self, inputs):
        futures = {item.request_id: asyncio.get_running_loop().create_future()
                   for item in inputs}
        self.submitted.extend(futures)
        self.futures.update(futures)
        return futures

    def abort(self, request_id):
        self.aborts.append(request_id)
        future = self.futures.get(request_id)
        if future is not None and not future.done():
            future.set_exception(RequestAborted(f"{request_id} aborted by engine"))
        return True

    def execute(self, inputs):  # 引擎后端不应再被按批执行
        raise AssertionError("engine backend must not be executed as a closed batch")

    async def settle(self, rid, value=None, error=None):
        future = self.futures[rid]
        if error is not None:
            future.set_exception(error)
        else:
            future.set_result([0.0, 1.0] if value is None else value)


@pytest.mark.parametrize("first_outcome", ["raises", "missing_future", "cancelled_future"])
def test_failed_engine_submission_returns_its_only_candidate_slot(first_outcome):
    class OneSlot(FakeEngine):
        def __init__(self, binding):
            super().__init__(binding, max_inflight=1)

        async def submit(self, inputs):
            if inputs[0].request_id == "first":
                if first_outcome == "raises":
                    raise RuntimeError("submit failed")
                if first_outcome == "missing_future":
                    return {}
            futures = await super().submit(inputs)
            for rid, future in futures.items():
                if rid == "first":
                    future.cancel()
                else:
                    future.set_result([1.0])
            return futures

    clock = ManualClock()

    async def scenario():
        node, made = build(OneSlot, clock, engine_for=("qwen-embed",))
        await node.start()
        first, second = node.submit_many([
            Request(rid, "qwen-embed", "text", slo_ms=100) for rid in ("first", "second")])
        clock.advance_ms(10)
        assert (await first)["status"] == "failed"
        assert (await second)["status"] == "completed"
        assert made["qwen-embed"].submitted[-1] == "second"
        assert node.snapshot()["inflight"] == {"qwen-embed": 0}
        await node.stop()

    run(scenario)


def test_slow_din_keeps_coalescing_without_blocking_embedding_candidates():
    class CompletingEngine(FakeEngine):
        async def submit(self, inputs):
            futures = await super().submit(inputs)
            for future in futures.values():
                future.set_result([1.0])
            return futures

    clock = ManualClock()

    async def scenario():
        node, made = build(lambda b: Gated(b) if b.id == "din" else CompletingEngine(b), clock)
        din = made["din"]
        await node.start()
        payload = {"sequence_length": 1}
        try:
            initial = [node.submit(Request(rid, "din", payload)) for rid in IDS[:8]]
            assert await asyncio.to_thread(din.entered.wait, 2)
            early = node.submit(Request("din-early", "din", payload))
            embedding = node.submit(Request("embedding", "qwen-embed", "text", slo_ms=30))
            clock.advance_ms(6)
            assert (await asyncio.wait_for(embedding, 2))["status"] == "completed"
            assert made["qwen-embed"].submitted == ["embedding"]
            assert node.stage("din-early") == QUEUED and not din.release.is_set()
            later = node.submit(Request("din-later", "din", payload))
        finally:
            din.release.set()
            await node.stop()
        assert all(f.result()["status"] == "completed" for f in [*initial, early, later])
        assert din.received == [IDS[:8], ["din-early", "din-later"]]

    run(scenario)


def test_engine_backend_keeps_bounded_candidates_and_reports_stages():
    clock = ManualClock()

    async def scenario():
        node, made = build(FakeEngine, clock, engine_for=("qwen-embed",))
        await node.start()
        backend = made["qwen-embed"]
        assert isinstance(made["din"], MockBackend)  # 同一节点内混合引擎型与同步型后端
        futures = [node.submit(Request(rid, "qwen-embed", "text")) for rid in IDS[:12]]
        await asyncio.sleep(0.01)
        # 候选窗口上限 4：只交出 4 条，其余保持 selected/queued，由后续完成腾出容量。
        assert backend.submitted == IDS[:4]
        assert [node.stage(rid) for rid in IDS[:4]] == [SUBMITTED] * 4
        assert [node.stage(rid) for rid in IDS[4:8]] == [SELECTED] * 4
        assert [node.stage(rid) for rid in IDS[8:12]] == [QUEUED] * 4
        assert node.snapshot()["inflight"] == {"qwen-embed": 4}

        assert node.cancel("r05")["status"] == "cancelled"  # selected：不到达引擎
        await backend.settle("r01")
        await asyncio.sleep(0.01)
        assert backend.submitted == [*IDS[:4], "r04"]  # 腾出一条容量才交出下一条
        assert node.snapshot()["inflight"] == {"qwen-embed": 4}

        await asyncio.to_thread(node.notify_engine_event, "engine_selected",
                                request_ids=["r04"], step=3)
        await asyncio.sleep(0.01)
        live = node.result("r04")
        assert (live["status"], live["stage"], live["engine_selected"]) == ("pending", SUBMITTED, True)
        assert "engine_selected" not in node.result("r00")  # 引擎尚未选中已提交的另一条

        verdict = node.cancel("r02")  # submitted：向引擎请求中止
        assert verdict["abort_requested"] is True and verdict["status"] == "cancel_pending"
        assert backend.aborts == ["r02"]
        assert (await futures[2])["detail"] == ABORTED_AFTER_CANCEL
        await asyncio.sleep(0.01)
        assert backend.submitted[-1] == "r06"  # r02 腾出的容量交给了下一条候选（r05 已取消）

        assert (await futures[1])["output"] == [0.0, 1.0]
        await backend.settle("r06", error=RuntimeError("engine failure"))
        for rid in ("r00", "r03", "r04"):
            await backend.settle(rid)
        clock.advance_ms(10)  # 让仍排队的 r08–r11 到达 wait_limit，进入候选窗口
        stopping = asyncio.create_task(node.stop())  # 排空剩余候选
        for _ in range(200):
            if stopping.done():
                break
            await asyncio.sleep(0.01)
            for rid, future in list(backend.futures.items()):
                if not future.done() and node.stage(rid) == SUBMITTED:
                    await backend.settle(rid)
        await stopping
        results = await asyncio.gather(*futures)
        status = {rid: r["status"] for rid, r in zip(IDS[:12], results)}
        assert status["r02"] == "cancelled" and status["r05"] == "cancelled"
        assert status["r06"] == "failed"
        assert [rid for rid, state in status.items() if state == "completed"] == [
            rid for rid in IDS[:12] if rid not in ("r02", "r05", "r06")]
        assert "r05" not in backend.submitted  # 取消的候选从未到达引擎
        assert max(len(b["request_ids"]) for b in node.snapshot()["recent_batches"]) <= 4
        assert node.snapshot()["inflight"] == {"qwen-embed": 0}
        await node.stop()
    run(scenario)


def test_engine_backend_must_declare_a_finite_candidate_window():
    class Unbounded(FakeEngine):
        def __init__(self, binding):
            super().__init__(binding, max_inflight=None)

    with pytest.raises(ValueError, match="max_inflight"):
        build(Unbounded, ManualClock())
