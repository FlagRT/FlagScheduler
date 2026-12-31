"""实例簿记：在途批次计数与执行耗时 EWMA（无锁，事件循环线程内更新）。"""
from __future__ import annotations

from dataclasses import dataclass

_EWMA_ALPHA = 0.3


@dataclass
class InstanceHandle:
    binding_id: str
    backend: object
    device_info: dict | None = None
    scheduler_info: dict | None = None
    in_flight: int = 0
    execution_ewma_ms: float | None = None

    def acquire(self) -> None:
        self.in_flight += 1

    def release(self, execution_ms: float) -> None:
        self.in_flight = max(0, self.in_flight - 1)
        if self.execution_ewma_ms is None:
            self.execution_ewma_ms = float(execution_ms)
        else:
            self.execution_ewma_ms = (
                _EWMA_ALPHA * execution_ms + (1 - _EWMA_ALPHA) * self.execution_ewma_ms
            )

    def snapshot(self) -> dict:
        return {"binding_id": self.binding_id, "in_flight": self.in_flight,
                "execution_ewma_ms": self.execution_ewma_ms}


class InstanceRegistry:
    def __init__(self) -> None:
        self._instances: dict[str, InstanceHandle] = {}

    def register(self, binding_id: str, backend) -> InstanceHandle:
        handle = InstanceHandle(
            binding_id=binding_id, backend=backend,
            device_info=getattr(backend, "device_info", None),
            scheduler_info=getattr(backend, "scheduler_info", None))
        self._instances[binding_id] = handle
        return handle

    def get(self, binding_id: str) -> InstanceHandle | None:
        return self._instances.get(binding_id)

    def snapshot(self) -> list[dict]:
        return [handle.snapshot() for handle in self._instances.values()]
