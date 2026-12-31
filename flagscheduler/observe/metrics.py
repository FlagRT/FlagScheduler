"""滑动窗口指标：分段耗时分位、终态计数与批次统计。纯标准库。

只做无锁的单线程更新（与节点事件循环同线程），窗口按样本数截断；
分位数用最近邻秩（nearest-rank），不插值，保证可复现测试。
"""
from __future__ import annotations

from collections import Counter, deque

_DURATIONS = ("queue_ms", "execution_ms", "e2e_ms")
_QUANTILES = (("p50", 0.50), ("p95", 0.95), ("p99", 0.99))


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    index = min(len(values) - 1, int(round(q * (len(values) - 1))))
    return values[index]


class MetricsWindows:
    """请求级分段耗时（按 binding）+ 终态计数 + 批次填充统计。"""

    def __init__(self, window: int = 1024) -> None:
        self._window = max(1, int(window))
        self._by_binding: dict[str, dict[str, deque]] = {}
        self.status_counts: Counter[str] = Counter()
        self.batch_count = 0
        self.batch_size_total = 0
        self.batch_fill_total = 0.0

    def _lane(self, binding: str) -> dict[str, deque]:
        lanes = self._by_binding.setdefault(
            binding, {name: deque(maxlen=self._window) for name in _DURATIONS}
        )
        return lanes

    def observe_request(self, binding: str, status: str, *, queue_ms: float | None = None,
                        execution_ms: float | None = None,
                        e2e_ms: float | None = None) -> None:
        self.status_counts[status] += 1
        lane = self._lane(binding)
        for name, value in (("queue_ms", queue_ms),
                            ("execution_ms", execution_ms),
                            ("e2e_ms", e2e_ms)):
            if value is not None:
                lane[name].append(float(value))

    def observe_batch(self, binding: str, size: int, fill_ratio: float) -> None:
        self.batch_count += 1
        self.batch_size_total += size
        self.batch_fill_total += max(0.0, fill_ratio)

    def summary(self) -> dict:
        bindings = {}
        for binding, lane in self._by_binding.items():
            samples = len(lane["e2e_ms"])
            entry = {"samples": samples}
            for name in _DURATIONS:
                ordered = sorted(lane[name])
                entry[name] = {label: _percentile(ordered, q) for label, q in _QUANTILES}
            bindings[binding] = entry
        return {
            "window": self._window,
            "requests": dict(self.status_counts),
            "batches": {
                "count": self.batch_count,
                "avg_size": (self.batch_size_total / self.batch_count
                             if self.batch_count else None),
                "avg_fill_ratio": (self.batch_fill_total / self.batch_count
                                   if self.batch_count else None),
            },
            "bindings": bindings,
        }
