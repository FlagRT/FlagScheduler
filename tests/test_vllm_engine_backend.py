"""vLLM 引擎型后端：逐请求候选提交、线程桥接、中止确认与选中记录。

用假的 vLLM 引擎对象替换 ``create_engine``，不依赖 vLLM，也不触碰设备——这里验证的
是 FlagScheduler 这一侧的控制逻辑。真实 AsyncLLM 的行为（引擎核心子进程里的
scheduler_cls 解析、设备执行）属于真机验收，不在本文件范围。
"""
import asyncio
import json
import threading
import time
from types import SimpleNamespace

import pytest

from fake_vllm import RecordingEngine, install
from flagscheduler import vllm_engine
from flagscheduler.config import BindingConfig, parse_config
from flagscheduler.contracts import ExecutionInput, Request, RequestAborted
from flagscheduler.integrations.versions import SUPPORTED_VERSIONS, public_version
from flagscheduler.runtime import NodeRuntime
from flagscheduler.vllm_engine import VllmEngineBackend

SCHEDULER = "flagscheduler.integrations.vllm_scheduler.FlagScheduler"


def test_create_engine_constructs_real_async_engine_args(monkeypatch, tmp_path):
    pytest.importorskip("vllm")
    if public_version(vllm_engine.installed_vllm_version()) not in SUPPORTED_VERSIONS:
        pytest.skip("requires a supported vLLM installation")
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    def start(args):
        assert isinstance(args, AsyncEngineArgs)
        assert args.enable_log_requests is False
        assert (args.model, args.runner, args.max_model_len) == (str(tmp_path), "pooling", 512)
        return args

    monkeypatch.setattr(AsyncLLM, "from_engine_args", staticmethod(start))
    assert isinstance(vllm_engine.create_engine(str(tmp_path), {"max_model_len": 512}),
                      AsyncEngineArgs)


@pytest.fixture
def harness(tmp_path, monkeypatch):
    made = {}

    def create_engine(model_path, llm_options):
        made["engine"] = RecordingEngine()
        made["llm_options"] = llm_options
        made["model_path"] = model_path
        return made["engine"]

    install(monkeypatch, tmp_path, create_engine)

    def build(**options):
        base = {"model_path": "/models/Qwen3-Embedding-0.6B", "max_inflight": 8,
                "trace_dir": str(tmp_path / "trace")}
        base.update(options)
        binding = BindingConfig("qwen-embed", "Qwen/Qwen3-Embedding-0.6B", "vllm-engine", base, {})
        return VllmEngineBackend(binding), made

    yield SimpleNamespace(build=build, made=made, tmp_path=tmp_path)




def inputs(*ids, priority=0):
    return [ExecutionInput(rid, f"text {rid}", priority) for rid in ids]


def test_each_request_is_submitted_as_its_own_candidate_on_the_engine_thread(harness):
    backend, made = harness.build()
    assert backend.max_inflight == 8
    futures = asyncio.run(backend.submit(inputs("a", "b", "c", priority=3)))
    engine = made["engine"]
    assert [call["request_id"] for call in engine.added] == ["a", "b", "c"]
    assert [call["prompt"] for call in engine.added] == ["text a", "text b", "text c"]
    # FlagScheduler 优先级越大越先，vLLM 越小越先：取负后再交给引擎。
    assert {call["priority"] for call in engine.added} == {-3}
    assert {call["task"] for call in engine.added} == {"embed"}
    assert engine.threads == {backend._thread.ident} and backend._thread.is_alive()
    assert backend._thread.ident != threading.get_ident()  # 不在调用方线程上执行
    assert set(futures) == {"a", "b", "c"} and not any(f.done() for f in futures.values())
    assert made["model_path"] == "/models/Qwen3-Embedding-0.6B"
    backend.close()
    assert engine.shutdown_called and not backend._thread.is_alive()


def test_results_are_bridged_back_to_the_callers_event_loop(harness):
    backend, made = harness.build()
    engine = made["engine"]

    async def scenario():
        futures = await backend.submit(inputs("a", "b"))
        await asyncio.to_thread(engine.finish, "b", [0.25, 0.5])
        assert await asyncio.wait_for(futures["b"], 5) == [0.25, 0.5]
        assert not futures["a"].done()
        engine.finish("a", [1.0])
        assert await asyncio.wait_for(futures["a"], 5) == [1.0]
    asyncio.run(scenario())
    backend.close()


def test_cancelled_candidate_is_aborted_by_the_engine_and_reported_as_aborted(harness):
    backend, made = harness.build()
    engine = made["engine"]

    async def scenario():
        futures = await backend.submit(inputs("a", "b"))
        assert backend.abort("b") is True
        # abort 在引擎循环上异步执行：等到这条请求的 future 完成，再核对引擎侧的记录。
        with pytest.raises(RequestAborted):
            await asyncio.wait_for(futures["b"], 5)
        assert engine.aborted == ["b"]
        assert not futures["a"].done()  # 只中止被取消的那一条
        assert backend.abort("ghost") is True  # 已发出的中止请求总是返回 True
    asyncio.run(scenario())
    backend.close()


def test_engine_rejecting_one_request_fails_only_that_request(harness):
    backend, made = harness.build(max_inflight=4)
    engine = made["engine"]
    engine.reject.add("bad")

    async def scenario():
        futures = await backend.submit(inputs("ok-1", "bad", "ok-2"))
        with pytest.raises(ValueError, match="exceeds model length"):
            await asyncio.wait_for(futures["bad"], 5)
        assert not futures["ok-1"].done() and not futures["ok-2"].done()
    asyncio.run(scenario())
    backend.close()


def test_count_cost_uses_the_metering_tokenizer_and_rejects_overlong_input(harness):
    backend, _ = harness.build()
    assert backend.count_cost("one two three") == 3
    with pytest.raises(ValueError, match="exceeds model length"):  # max_model_len=12
        backend.count_cost(" ".join(["w"] * 13))
    with pytest.raises(ValueError, match="nonempty text"):
        backend.count_cost("   ")
    backend.close()


def test_startup_failure_is_reported_instead_of_raising_in_the_thread(harness, monkeypatch):
    def broken(model_path, llm_options):
        raise OSError("device busy")
    monkeypatch.setattr(vllm_engine, "create_engine", broken)
    with pytest.raises(RuntimeError, match="failed to start") as caught:
        harness.build()
    assert isinstance(caught.value.__cause__, OSError)


def test_requires_explicit_model_path_and_finite_candidate_window(harness):
    with pytest.raises(ValueError, match="model_path"):
        harness.build(model_path="")
    with pytest.raises(ValueError, match="max_inflight"):
        harness.build(max_inflight=0)
    with pytest.raises(ValueError, match="unknown vllm-engine options"):
        harness.build(unexpected=True)


def test_scheduler_is_selected_exactly_and_version_locked(harness, monkeypatch):
    backend, made = harness.build()
    assert "scheduler_cls" not in made["llm_options"]  # 保存的选择是原生 Default
    assert backend.scheduler_info["labels"] == ["Default", "Currently"]
    backend.close()

    backend, made = harness.build(llm_options={"scheduler_cls": SCHEDULER},
                                  expect_version="0.21.0", trace=False)
    assert made["llm_options"]["scheduler_cls"] == SCHEDULER
    assert backend.scheduler_info["labels"] == ["Currently"]
    assert backend._trace_path is None  # 关闭记录时不写选中记录
    backend.close()

    with pytest.raises(ValueError, match="exact expect_version"):
        harness.build(llm_options={"scheduler_cls": SCHEDULER}, expect_version="0.20.2")
    with pytest.raises(ValueError, match="exact expect_version"):
        harness.build(llm_options={"scheduler_cls": SCHEDULER})  # 未声明版本
    with pytest.raises(ValueError, match="model_path rather than llm_options.model"):
        harness.build(llm_options={"model": "/weights"})


def test_engine_selection_records_are_drained_in_order(harness):
    backend, _ = harness.build()
    trace = backend._trace_path
    assert trace.name == "qwen-embed.jsonl" and not trace.exists()
    assert backend.drain_engine_events() == []
    first = {"seq": 1, "event": "engine_selected", "scheduler": "FlagScheduler",
             "decision": "shortest_remaining_first",
             "admitted": [{"request_id": "r1", "new_tokens": 20},
                          {"request_id": "r5", "new_tokens": 40}], "resumed": []}
    with trace.open("a", encoding="utf-8") as sink:
        sink.write(json.dumps(first) + "\n")
        sink.write(json.dumps({"seq": 2, "event": "engine_selected", "scheduler": "FlagScheduler",
                               "decision": "shortest_remaining_first", "resumed": [],
                               "admitted": [{"request_id": "r3", "new_tokens": 60}]})[:28])
    drained = backend.drain_engine_events()
    assert [(kind, fields["request_ids"]) for kind, fields in drained] == [
        ("engine_selected", ["r1", "r5"])]
    assert drained[0][1]["decision"] == "shortest_remaining_first"
    second = json.dumps({"seq": 2, "event": "engine_selected", "scheduler": "FlagScheduler",
                         "decision": "shortest_remaining_first", "resumed": [],
                         "admitted": [{"request_id": "r3", "new_tokens": 60}]})
    with trace.open("a", encoding="utf-8") as sink:
        sink.write(second[28:] + "\n")  # 引擎把这一行写完了
    assert [fields["request_ids"] for _, fields in backend.drain_engine_events()] == [["r3"]]
    assert [event["seq"] for event in backend.engine_selection()] == [1, 2]
    assert backend.drain_engine_events() == []
    backend.close()


def test_runtime_observes_engine_selection_through_the_real_backend(harness):
    backend, made = harness.build(max_inflight=2)
    engine = made["engine"]
    config = parse_config({
        "schema_version": 1, "max_pending": 16,
        "bindings": [{"id": "qwen-embed", "model": "Qwen/Qwen3-Embedding-0.6B", "backend": "vllm-engine",
                      "options": {"model_path": "/models/Qwen3-Embedding-0.6B", "max_inflight": 2,
                                  "trace_dir": str(harness.tmp_path / "trace")},
                      "policy": {"policy_version": "t", "bucket_upper_bounds": [16], "max_batch_size": 8,
                                 "max_total_tokens": 128, "max_wait_ms": 0.0}}]})

    async def scenario():
        node = NodeRuntime(config, backend_factory=lambda binding: backend, clock=time.monotonic_ns)
        await node.start()
        try:
            futures = [node.submit(Request(rid, "qwen-embed", f"{rid} text")) for rid in ("r0", "r1", "r2")]
            await asyncio.sleep(0.05)
            assert [call["request_id"] for call in engine.added] == ["r0", "r1"]  # 候选窗口上限 2
            assert node.stage("r2") in ("queued", "selected")
            internal = {rid: engine.collectors[rid].request_id for rid in ("r0", "r1")}
            with backend._trace_path.open("a", encoding="utf-8") as sink:
                sink.write(json.dumps({"seq": 1, "event": "engine_selected", "scheduler": "S",
                                       "decision": "d", "resumed": [internal["r0"]],
                                       "admitted": [{"request_id": internal["r1"], "new_tokens": 2},
                                                    {"request_id": internal["r0"], "new_tokens": 2}]}) + "\n")
            await asyncio.sleep(0.2)  # 节点循环按 ENGINE_POLL_S 读取选中记录
            for rid in ("r0", "r1"):
                live = node.result(rid)
                assert (live["stage"], live["engine_selected"]) == ("submitted", True)
            engine.finish("r1", [0.5])
            assert (await asyncio.wait_for(futures[1], 5))["output"] == [0.5]
            await asyncio.sleep(0.05)
            assert [call["request_id"] for call in engine.added] == ["r0", "r1", "r2"]
            for rid in ("r0", "r2"):
                engine.finish(rid, [1.0])
            await asyncio.wait_for(asyncio.gather(*futures), 5)
            selected = [e for e in node.events.recent() if e["kind"] == "engine_selected"]
            assert [e["request_ids"] for e in selected] == [["r1", "r0"]]
            assert [item["engine_request_id"] for item in selected[0]["admitted"]] == [
                internal["r1"], internal["r0"]]
            assert selected[0]["resumed"] == ["r0"]
            assert selected[0]["resumed_engine_request_ids"] == [internal["r0"]]
            assert node.result("r1")["engine_selected"] is True
            assert node.snapshot()["inflight"] == {"qwen-embed": 0}
            assert node.snapshot()["bindings"][0]["max_inflight"] == 2
        finally:
            await node.stop()
    asyncio.run(scenario())
    assert engine.shutdown_called
    assert not backend._thread.is_alive()
