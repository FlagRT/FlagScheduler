"""观测层：滑动窗口分位、事件 sink 与 Prometheus 文本导出。"""
import json

from flagscheduler.observe import EventBus, MetricsWindows, render_prometheus


class TestMetricsWindows:
    def test_percentiles_use_nearest_rank(self):
        windows = MetricsWindows()
        windows.observe_request("b", "completed", queue_ms=10.0,
                                execution_ms=20.0, e2e_ms=30.0)
        windows.observe_request("b", "completed", queue_ms=20.0,
                                execution_ms=40.0, e2e_ms=60.0)
        windows.observe_request("b", "failed", e2e_ms=5.0)
        summary = windows.summary()
        lane = summary["bindings"]["b"]
        assert lane["queue_ms"] == {"p50": 10.0, "p95": 20.0, "p99": 20.0}
        assert lane["execution_ms"]["p99"] == 40.0
        assert lane["e2e_ms"]["p50"] == 30.0  # [5,30,60] nearest-rank 中位
        assert summary["requests"] == {"completed": 2, "failed": 1}

    def test_window_truncates_by_sample_count(self):
        windows = MetricsWindows(window=3)
        for i in range(5):
            windows.observe_request("b", "completed", e2e_ms=float(i))
        assert windows.summary()["bindings"]["b"]["samples"] == 3

    def test_empty_lanes_report_none(self):
        windows = MetricsWindows()
        summary = windows.summary()
        assert summary["bindings"] == {}
        assert summary["batches"] == {"count": 0, "avg_size": None, "avg_fill_ratio": None}

    def test_batch_statistics(self):
        windows = MetricsWindows()
        windows.observe_batch("b", 8, 1.0)
        windows.observe_batch("b", 4, 0.5)
        batches = windows.summary()["batches"]
        assert batches == {"count": 2, "avg_size": 6.0, "avg_fill_ratio": 0.75}


class TestEventBus:
    def test_recent_respects_limit_and_order(self):
        bus = EventBus(maxlen=4)
        for i in range(6):
            bus.emit("request_accepted", request_id=f"r{i}")
        events = bus.recent(3)
        assert [e["request_id"] for e in events] == ["r3", "r4", "r5"]
        assert bus.recent(10)[0]["request_id"] == "r2"  # 环形缓冲截断到 4 条

    def test_sink_writes_jsonl_and_closes(self, tmp_path):
        path = tmp_path / "events.jsonl"
        bus = EventBus(sink_path=path)
        bus.emit("request_accepted", request_id="a", binding="q")
        bus.emit("request_finished", request_id="a", status="completed")
        bus.close()
        lines = [json.loads(line) for line in path.read_text().splitlines()]
        assert [e["kind"] for e in lines] == ["request_accepted", "request_finished"]
        assert lines[0]["seq"] == 1 and lines[1]["seq"] == 2

    def test_sink_failure_degrades_without_raising(self, tmp_path):
        bus = EventBus(sink_path=tmp_path / "missing-dir-nested" / "e.jsonl")
        bus.emit("request_accepted", request_id="a")  # 不应抛出
        assert bus.recent(1)[0]["request_id"] == "a"

    def test_subscribe_delivers_synchronously_and_isolates_errors(self):
        bus = EventBus()
        seen = []

        def bad_listener(event):
            raise RuntimeError("observer boom")

        def good_listener(event):
            seen.append((event["seq"], event["kind"], event["rid"]))

        bus.subscribe(bad_listener)
        bus.subscribe(good_listener)
        bus.subscribe(good_listener)  # 重复注册忽略
        bus.emit("batch_selected", rid="r1")
        assert seen == [(1, "batch_selected", "r1")]
        bus.unsubscribe(good_listener)
        bus.emit("batch_dispatched", rid="r1")
        assert seen == [(1, "batch_selected", "r1")]


def test_prometheus_export_shape():
    windows = MetricsWindows()
    windows.observe_request("qwen-embed", "completed", queue_ms=1.5,
                            execution_ms=2.5, e2e_ms=4.0)
    windows.observe_batch("qwen-embed", 8, 1.0)
    text = render_prometheus({"active": 0, "queued": 2}, windows.summary())
    lines = text.splitlines()
    assert "# TYPE flagscheduler_requests_total counter" in lines
    assert 'flagscheduler_requests_total{status="completed"} 1' in lines
    assert "flagscheduler_queue_depth 2" in lines
    assert ("flagscheduler_e2e_ms{binding=\"qwen-embed\", quantile=\"0.5\"} 4.000"
            in lines)
    # 每个样本前都有 HELP/TYPE，无 NaN/None 泄漏
    assert "None" not in text
    assert text.count("# HELP flagscheduler_e2e_ms ") == 3
