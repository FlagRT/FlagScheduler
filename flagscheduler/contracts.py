"""Versioned, framework-neutral node data contracts."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Protocol, Sequence


def positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def finite_number(value, name: str, minimum=0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name} must be finite and >= {minimum}")
    return float(value)


@dataclass(frozen=True)
class Request:
    request_id: str
    binding: str
    payload: Any
    priority: int = 0
    slo_ms: float | None = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        for name in ("request_id", "binding"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"{name} must be a nonempty string")
        if isinstance(self.priority, bool) or not isinstance(self.priority, int):
            raise ValueError("priority must be an integer")
        if self.slo_ms is not None:
            finite_number(self.slo_ms, "slo_ms")
        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be an object")

    @classmethod
    def from_dict(cls, value: dict):
        if not isinstance(value, dict):
            raise ValueError("request must be a JSON object")
        unknown = value.keys() - {"request_id", "binding", "payload", "priority", "slo_ms", "metadata"}
        if unknown:
            raise ValueError(f"unknown request fields: {sorted(unknown)}")
        if not {"request_id", "binding", "payload"} <= value.keys():
            raise ValueError("request_id, binding and payload are required")
        return cls(**value)


@dataclass(frozen=True)
class ExecutionInput:
    request_id: str
    payload: Any
    priority: int = 0
    deadline_mono_ns: int | None = None
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ExecutionOutput:
    request_id: str
    value: Any


class RequestAborted(Exception):
    """引擎型后端确认：该请求在取消后被引擎中止，未产生结果。

    由 Backend.submit 返回的 future 抛出；runtime 据此把请求记为 cancelled
    （detail 写明是中止而不是执行后丢弃）。后端不得用它表达执行失败。
    """


class Backend(Protocol):
    """One instance per binding. Calls are serialized by NodeRuntime.

    Cost must use the same tokenizer/preprocessing as execute. Results carry
    IDs; completion order is irrelevant. No backend retry is implied.

    可选钩子（runtime 用 getattr 探测，不实现即保持既有行为）：

    - ``abort(request_id) -> bool``：对**已提交**的请求发出中止请求，返回是否已发出。
      不实现时已提交请求只能等执行结束后丢弃结果。
    - ``submit(inputs) -> dict[str, asyncio.Future]`` + ``max_inflight: int``：
      引擎型后端。请求不再按批阻塞执行，而是逐个作为并发候选交给引擎，由引擎内部
      调度器决定执行顺序；runtime 保证在途请求数不超过 ``max_inflight``。返回的
      future 在节点事件循环上完成，结果为 JSON 可串行的输出值，失败抛异常，
      被引擎中止抛 ``RequestAborted``。实现 submit 的后端不再被调用 execute。
    """
    def count_cost(self, payload: Any) -> int: ...
    def execute(self, inputs: Sequence[ExecutionInput]) -> Sequence[ExecutionOutput]: ...
    def close(self) -> None: ...


class Planner(Protocol):
    """Future SLO policies can implement this without changing the UI/backend.

    Planner must emit each submitted ID exactly once and preserve all budgets,
    compatibility and policy snapshots. Callbacks run on the node event loop.

    Optional lifecycle hooks (v0.2.0); the runtime probes them with getattr and
    degrades gracefully when a custom planner does not implement them:
    - cancel(request_id) -> bool: remove a not-yet-dispatched request.
    - sweep_expired(now_mono_ns) -> list[str]: collect queue-deadline-expired
      request IDs; the runtime records them as timed_out without dispatching.
    """
    def submit(self, request) -> None: ...
    def poll_ready(self, now_mono_ns: int) -> list: ...
    def next_wakeup_mono_ns(self) -> int | None: ...
    def flush(self) -> list: ...

    @property
    def pending_count(self) -> int: ...

    def cancel(self, request_id: str) -> bool: ...
    def sweep_expired(self, now_mono_ns: int) -> list[str]: ...
