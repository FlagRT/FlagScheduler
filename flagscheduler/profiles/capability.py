"""执行能力描述：从 backend 属性提取静态能力报告（v1）。

设备/框架的主动探测（动态 shape 范围、异步队列深度、显存水位）是后续
Backend Adapter 能力矩阵的演进项；当前只聚合后端自述的 device_info 与
scheduler_info，口径与 snapshot 一致。
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CapabilityReport:
    binding_id: str
    backend: str
    device: dict | None
    scheduler: dict | None

    def as_dict(self) -> dict:
        return {"binding_id": self.binding_id, "backend": self.backend,
                "device": self.device, "scheduler": self.scheduler}


def capability_matrix(runtime) -> list[dict]:
    """节点内全部 binding 的能力矩阵（按 snapshot 口径只读聚合）。"""
    snapshot = runtime.snapshot()
    matrix = []
    for binding in snapshot["bindings"]:
        matrix.append(CapabilityReport(
            binding_id=binding["id"], backend=binding["backend"],
            device=binding.get("device"), scheduler=binding.get("scheduler"),
        ).as_dict())
    return matrix
