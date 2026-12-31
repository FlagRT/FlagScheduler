"""观测层：滑动窗口指标、结构化事件与 Prometheus 导出。

与节点事件循环同线程更新，无锁；不承担调度决策或执行职责。
"""
from .events import EventBus
from .export import render_prometheus
from .metrics import MetricsWindows

__all__ = ["EventBus", "MetricsWindows", "render_prometheus"]
