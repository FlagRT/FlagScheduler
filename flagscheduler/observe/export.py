"""Prometheus 文本格式导出（version=0.0.4，纯标准库渲染）。"""
from __future__ import annotations


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _sample(name: str, value, help_text: str, metric_type: str, **labels) -> str:
    if value is None:
        return ""
    label_text = ""
    if labels:
        label_text = "{" + ", ".join(
            f'{key}="{_escape(str(val))}"' for key, val in sorted(labels.items())
        ) + "}"
    value_text = f"{value:.3f}" if isinstance(value, float) else str(value)
    lines = [f"# HELP {name} {help_text}", f"# TYPE {name} {metric_type}",
             f"{name}{label_text} {value_text}"]
    return "\n".join(lines) + "\n"


_QUANTILE_LABELS = {"p50": "0.5", "p95": "0.95", "p99": "0.99"}


def render_prometheus(snapshot: dict, metrics_summary: dict) -> str:
    """节点快照 + 指标摘要 -> Prometheus 文本。值缺失的样本跳过不输出。"""
    parts: list[str] = []
    requests = metrics_summary.get("requests", {})
    for status in sorted(requests):
        parts.append(_sample(
            "flagscheduler_requests_total", requests[status],
            "Terminal request states.", "counter", status=status))
    parts.append(_sample(
        "flagscheduler_active_requests", snapshot.get("active"),
        "Accepted requests without a terminal state.", "gauge"))
    parts.append(_sample(
        "flagscheduler_queue_depth", snapshot.get("queued"),
        "Queued (undispatched) requests inside the planner.", "gauge"))
    batches = metrics_summary.get("batches", {})
    parts.append(_sample(
        "flagscheduler_batches_total", batches.get("count"),
        "Dispatched batches.", "counter"))
    parts.append(_sample(
        "flagscheduler_batch_avg_size", batches.get("avg_size"),
        "Average batch size over the process lifetime.", "gauge"))
    parts.append(_sample(
        "flagscheduler_batch_avg_fill_ratio", batches.get("avg_fill_ratio"),
        "Average batch fill ratio (size / max_batch_size).", "gauge"))
    for binding, lane in sorted(metrics_summary.get("bindings", {}).items()):
        for duration in ("queue_ms", "execution_ms", "e2e_ms"):
            for label, value in lane.get(duration, {}).items():
                parts.append(_sample(
                    f"flagscheduler_{duration}", value,
                    f"{duration} by quantile for one binding.", "gauge",
                    binding=binding, quantile=_QUANTILE_LABELS.get(label, label)))
    return "".join(parts)
