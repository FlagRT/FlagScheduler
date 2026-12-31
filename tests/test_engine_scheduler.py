"""引擎内部调度器：候选选择决策、选中记录、版本锁定，以及对真实 vLLM 调度器的离线核对。

纯逻辑部分不依赖 vLLM。真实调度器核对需要已安装受支持 vLLM 的解释器，并显式开启：
    FLAGSCHEDULER_VLLM_SCHEDULER_TESTS=1 python -m pytest tests/test_engine_scheduler.py
它在无设备进程里用已安装 vLLM 的真实 Scheduler 类跑原生调度代码（约 1 分钟），
验证的是调度算法与适配器，不是真机。
"""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from flagscheduler.integrations import candidate_queue as cq
from flagscheduler.integrations import versions
from flagscheduler.integrations.scheduler_trace import (TRACE_ENV, SchedulerTrace,
                                                         read_trace)
from flagscheduler.integrations.vllm_seam import check_waiting_queue

VLLM_OPT_IN = "FLAGSCHEDULER_VLLM_SCHEDULER_TESTS"
HAS_VLLM = importlib.util.find_spec("vllm") is not None


def request(rid, tokens, priority=0, computed=0):
    return SimpleNamespace(request_id=rid, priority=priority, num_tokens=tokens,
                           num_computed_tokens=computed)


class FakeQueue:
    """RequestQueue 接口的最小实现：priority 模式下 prepend 等价于 add（同原生）。"""

    def __init__(self, priority_mode=False):
        self.items = []
        self.priority_mode = priority_mode

    def add_request(self, item):
        self.items.append(item)

    def prepend_request(self, item):
        self.items.append(item) if self.priority_mode else self.items.insert(0, item)

    def prepend_requests(self, items):
        for item in items:
            self.prepend_request(item)

    def remove_request(self, item):
        self.items.remove(item)

    def remove_requests(self, items):
        for item in items:
            if item in self.items:
                self.items.remove(item)

    def peek_request(self):
        return self.items[0]

    def pop_request(self):
        return self.items.pop(0)

    def __bool__(self):
        return bool(self.items)

    def __len__(self):
        return len(self.items)

    def __iter__(self):
        return iter(self.items)


def drain(queue):
    picked = []
    while queue:
        picked.append(queue.pop_request().request_id)
    return picked


def test_decision_is_shortest_remaining_first_in_native_fcfs():
    native = FakeQueue()
    for item in (request("a", 300), request("b", 20), request("c", 120)):
        native.add_request(item)
    assert drain(cq.CandidateQueue(native, by_priority=False)) == ["b", "c", "a"]
    assert native.items == []  # 原生队列与包装保持同步


def test_ties_keep_native_order():
    native = FakeQueue()
    for item in (request("first", 50), request("second", 20), request("third", 20)):
        native.add_request(item)
    assert drain(cq.CandidateQueue(native, by_priority=False)) == ["second", "third", "first"]


def test_decision_never_crosses_priority_boundaries():
    # 原生 priority 队列的顺序 = (priority, arrival)：数值小的在前。
    native = FakeQueue(priority_mode=True)
    for item in (request("a", 300, priority=0), request("c", 120, priority=0),
                 request("b", 20, priority=5)):
        native.add_request(item)
    # 最短的 b 优先级最低：只能排在 a、c 之后。
    assert drain(cq.CandidateQueue(native, by_priority=True)) == ["c", "a", "b"]


def test_remaining_tokens_accounts_for_partial_prefill():
    resumed = request("resumed", 300, computed=260)
    fresh = request("fresh", 50)
    candidates = [fresh, resumed]
    assert cq.remaining_tokens(resumed) == 40
    assert cq.choose_shortest_remaining(candidates, by_priority=False) is resumed


def test_native_control_chooser_is_the_untouched_head():
    candidates = [request("a", 300), request("b", 20)]
    assert cq.choose_native_head(candidates, by_priority=False) is candidates[0]


def test_preempted_request_is_resumed_first_under_fcfs():
    native = FakeQueue()
    for item in (request("a", 300), request("b", 20)):
        native.add_request(item)
    queue = cq.CandidateQueue(native, by_priority=False)
    queue.prepend_request(request("preempted", 50))
    assert queue.peek_request().request_id == "preempted"
    assert drain(queue) == ["preempted", "b", "a"]


def test_preempted_request_is_not_pinned_under_priority_policy():
    # 原生 priority 队列没有"队首"概念：被抢占的请求照常按 (priority, 剩余量) 参与选择。
    native = FakeQueue(priority_mode=True)
    for item in (request("a", 300, priority=0), request("c", 120, priority=0),
                 request("b", 20, priority=5)):
        native.add_request(item)
    queue = cq.CandidateQueue(native, by_priority=True)
    queue.prepend_request(request("preempted", 200, priority=5))
    assert drain(queue) == ["c", "a", "b", "preempted"]


def test_mutations_delegate_to_native_queue_and_reset_the_cached_choice():
    native = FakeQueue()
    a, b, c = request("a", 300), request("b", 20), request("c", 120)
    queue = cq.CandidateQueue(native, by_priority=False)
    queue.add_request(a)
    queue.add_request(b)
    assert queue.peek_request() is b
    queue.add_request(request("d", 5))
    assert queue.peek_request().request_id == "d"  # 新候选使缓存失效
    queue.remove_requests([queue.peek_request()])
    assert queue.peek_request() is b and len(queue) == 2 and bool(queue)
    queue.add_request(c)
    assert [item.request_id for item in queue] == ["a", "b", "c"]  # 迭代仍是原生顺序
    queue.remove_request(b)
    assert drain(queue) == ["c", "a"] and native.items == []


def test_empty_queue_peek_raises_like_native():
    with pytest.raises(IndexError):
        cq.CandidateQueue(FakeQueue(), by_priority=False).peek_request()


def test_trace_records_only_steps_that_selected_something(tmp_path, monkeypatch):
    path = tmp_path / "trace.jsonl"
    monkeypatch.setenv(TRACE_ENV, str(path))
    trace = SchedulerTrace.from_env(scheduler="FlagScheduler", decision=cq.POLICY_NAME)
    trace.open()
    idle = SimpleNamespace(scheduled_new_reqs=[], num_scheduled_tokens={},
                           scheduled_cached_reqs=None)
    assert trace.record(idle) is None
    step = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="r1"), SimpleNamespace(req_id="r5")],
        num_scheduled_tokens={"r1": 20, "r5": 40},
        scheduled_cached_reqs=SimpleNamespace(resumed_req_ids={"r9"}))
    assert trace.record(step, waiting_before=8)["admitted"] == [
        {"request_id": "r1", "new_tokens": 20}, {"request_id": "r5", "new_tokens": 40}]
    trace.record(step)
    trace.close()
    events, offset = read_trace(path)
    assert [event["admitted"][0]["request_id"] for event in events] == ["r1", "r1"]
    assert [event["seq"] for event in events] == [1, 2]
    assert events[0]["event"] == "engine_selected" and events[0]["resumed"] == ["r9"]
    assert offset == path.stat().st_size


def test_trace_is_off_unless_the_environment_asks_for_it(monkeypatch):
    monkeypatch.delenv(TRACE_ENV, raising=False)
    trace = SchedulerTrace.from_env(scheduler="FlagScheduler", decision=cq.POLICY_NAME)
    assert trace.enabled is False
    step = SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(req_id="r1")],
                           num_scheduled_tokens={"r1": 1}, scheduled_cached_reqs=None)
    event = trace.record(step)
    assert event["admitted"] == [{"request_id": "r1", "new_tokens": 1}]
    assert len(trace.records) == 1  # 引擎进程内仍有内存副本


def test_read_trace_leaves_a_partial_line_for_the_next_call(tmp_path):
    path = tmp_path / "trace.jsonl"
    path.write_text('{"seq": 1}\n{"seq"')
    events, offset = read_trace(path)
    assert events == [{"seq": 1}]
    with path.open("a") as sink:
        sink.write(": 2}\n")
    assert read_trace(path, offset)[0] == [{"seq": 2}]


def test_read_trace_tolerates_a_missing_file(tmp_path):
    assert read_trace(tmp_path / "absent.jsonl") == ([], 0)


@pytest.mark.parametrize("version", ["0.20.2", "0.20.2+empty", "0.21.0", "0.21.0+empty",
                                     "0.24.0", "0.24.0+empty"])
def test_supported_versions_including_local_build_labels(version):
    assert versions.check_version(version) == version


@pytest.mark.parametrize("version", ["0.19.0", "0.22.0", "0.21.1", "0.24.1", "1.0.0"])
def test_unsupported_versions_are_rejected_explicitly(version):
    with pytest.raises(RuntimeError, match="never falls back to native scheduling"):
        versions.check_version(version)


def test_builtin_classes_are_registered_for_both_modes():
    assert versions.builtin_class("flagscheduler", "sync").endswith(".FlagScheduler")
    assert versions.builtin_class("flagscheduler", "async").endswith(".FlagAsyncScheduler")
    assert versions.builtin_class("flagscheduler-native", "sync").endswith(".FlagNativeScheduler")
    assert versions.builtin_class("flagscheduler-native", "async").endswith(
        ".FlagNativeAsyncScheduler")
    assert set(versions.RESERVED_SCRIPT_IDS) == {"default", *versions.BUILTIN_SCHEDULERS}


def test_scheduler_seam_accepts_verified_queue_variants_only():
    class SelectQueue:
        def schedule(self):
            request_queue = self._select_waiting_queue_for_scheduling()
            request_queue.peek_request()
            request = request_queue.pop_request()
            return request

        def _select_waiting_queue_for_scheduling(self):
            return self.skipped_waiting or self.waiting or None

        def _preempt_request(self, request):
            self.waiting.prepend_request(request)

        def _enqueue_waiting_request(self, request):
            self.waiting.add_request(request)

    class DirectQueue(SelectQueue):
        def schedule(self):
            self.waiting.peek_request()
            return self.waiting.pop_request()

    class BypassQueue(SelectQueue):
        def schedule(self):
            return self.waiting[0]

    assert check_waiting_queue(SelectQueue) == []
    assert check_waiting_queue(DirectQueue) == []
    assert len(check_waiting_queue(BypassQueue)) == 1


@pytest.mark.skipif(HAS_VLLM, reason="此用例断言的是没有 vLLM 时的显式报错")
def test_scheduler_module_refuses_to_import_without_vllm():
    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run([sys.executable, "-B", "-c",
                           "import flagscheduler.integrations.vllm_scheduler"],
                          cwd=root, capture_output=True, text=True, timeout=120)
    assert proc.returncode != 0
    assert "vLLM is not installed" in proc.stderr


@pytest.mark.skipif(not HAS_VLLM, reason="需要已安装的 vLLM 才能核对真实调度器接缝")
def test_real_scheduler_seam_matches_the_verified_structure():
    from flagscheduler.integrations import vllm_scheduler
    assert vllm_scheduler.seam_report() == []
    assert versions.public_version(vllm_scheduler.VLLM_VERSION) in versions.SUPPORTED_VERSIONS


@pytest.mark.skipif(not HAS_VLLM, reason="requires the vLLM scheduler classes")
def test_engine_prefill_throttle_is_forwarded(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from flagscheduler.integrations import vllm_scheduler as live

    schedule = Mock()
    monkeypatch.setattr(live.Scheduler, "schedule", schedule)
    scheduler = object.__new__(live.FlagScheduler)
    scheduler.waiting = []
    scheduler.skipped_waiting = []
    scheduler.running = []
    scheduler.max_num_scheduled_tokens = 32
    scheduler.fs_trace = SimpleNamespace(record=Mock())
    assert scheduler.schedule(True) is schedule.return_value
    schedule.assert_called_once_with(True)
    scheduler.fs_trace.record.assert_called_once()


@pytest.mark.skipif(not (HAS_VLLM and os.environ.get(VLLM_OPT_IN)),
                    reason=f"真实 vLLM 调度器离线核对需显式开启：{VLLM_OPT_IN}=1（约 1 分钟）")
def test_real_vllm_scheduler_check_passes_and_detects_a_no_op_scheduler(tmp_path, monkeypatch):
    from flagscheduler.integrations import engine_scheduler_check as check
    check.prepare_offline_environment()  # 必须先于首次 import vLLM
    model_dir = check.write_synthetic_model(tmp_path / "model")
    report = check.run(model_dir, tmp_path / "run-1")
    passed, checks = check.judge(report)
    assert passed, [c for c in checks if not c["pass"]]
    # 变异：让"自定义"臂退化成取队头，判据必须报 FAIL——证明判据不是空转。
    from flagscheduler.integrations import vllm_scheduler as live
    monkeypatch.setitem(live.CHOOSERS, cq.POLICY_NAME, cq.choose_native_head)
    report = check.run(model_dir, tmp_path / "run-2")
    passed, checks = check.judge(report)
    assert not passed
    assert any("选中结果与原生不同" in c["check"] for c in checks if not c["pass"])
