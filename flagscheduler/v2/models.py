"""Adapt a served binding to an OIP V2 model over the shared NodeRuntime."""
from __future__ import annotations

import asyncio
import math
import uuid

from fastapi import HTTPException

from sched_engine.models.registry import get_profile

from ..contracts import Request
from .codecs import InputError, codec_for

_TRANSIENT = ("timed_out", "cancelled")


class ServedModel:
    """一个 binding 对外表现为一个 V2 模型。调用方只用模型名选服务。"""

    def __init__(self, node, binding):
        served = binding.served
        self.name = served["name"]
        self.node = node
        self.binding = binding
        self.codec = codec_for(served["codec"], get_profile(binding.model).task)
        self.priority = served["priority"]
        self.slo_ms = served["slo_ms"]

    def require_ready(self) -> None:
        if not self.node.is_accepting():
            raise HTTPException(503, f"Model {self.name} is not ready")

    def metadata(self) -> dict:
        return {"name": self.name, "versions": [self.binding.model_version], "platform": "",
                "inputs": self.codec.input_metadata(), "outputs": self.codec.output_metadata()}

    def scheduling(self, parameters: dict | None) -> tuple[int, float | None]:
        """请求级调度参数：parameters.priority / parameters.slo_ms。

        OIP 的 ``parameters`` 是开放字典，这里只读取这两个键，其余键忽略。请求级
        值优先于 binding 的 ``served.priority`` / ``served.slo_ms``；取值非法返回
        400（而不是让内部校验抛成 500）。``priority`` 越大越急，与内部 API 一致。
        """
        priority, slo_ms = self.priority, self.slo_ms
        if not parameters:
            return priority, slo_ms
        if "priority" in parameters:
            value = parameters["priority"]
            if isinstance(value, bool) or not isinstance(value, int):
                raise HTTPException(400, f"[{self.name}] parameters.priority must be an integer")
            priority = value
        if "slo_ms" in parameters:
            value = parameters["slo_ms"]
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value <= 0):
                raise HTTPException(400, f"[{self.name}] parameters.slo_ms must be a positive finite number")
            slo_ms = float(value)
        return priority, slo_ms

    async def predict(self, inputs, request_id: str | None, parameters: dict | None = None) -> dict:
        self.require_ready()
        request_id = request_id or f"api-{uuid.uuid4().hex}"
        priority, slo_ms = self.scheduling(parameters)
        try:
            items = self.codec.decode(inputs)
        except InputError as exc:
            raise HTTPException(400, f"[{self.name}] {exc}") from exc

        ids = [f"{request_id}:{index}" for index in range(len(items))]
        self.node.events.emit("api_received", request_id=request_id, model=self.name,
                              request_ids=ids, at_mono_ns=self._now())
        try:
            futures = self.node.submit_many([
                Request(rid, self.binding.id, item, priority=priority,
                        slo_ms=slo_ms, metadata={"api_request_id": request_id})
                for rid, item in zip(ids, items)
            ])
        except OverflowError as exc:
            raise HTTPException(503, f"Model {self.name} is not ready: node queue capacity reached; retry later") from exc
        except ValueError as exc:
            raise HTTPException(400, f"[{self.name}] {exc}") from exc
        # 客户端断开只会取消这次等待（shield 保护 gather）：已接纳的请求照常执行到终态，
        # 结果按请求 ID 留在运行时的结果历史里。断开不等于设备停止执行。
        records = await asyncio.shield(asyncio.gather(*futures))

        unfinished = [(rid, record) for rid, record in zip(ids, records)
                      if record["status"] != "completed"]
        if unfinished:
            self._raise_unfinished(unfinished, len(records))
        try:
            outputs = self.codec.encode([record["output"] for record in records])
        except ValueError as exc:
            raise HTTPException(500, f"[{self.name}] backend output violated its contract: {exc}") from exc
        return {"model_name": self.name, "model_version": None, "id": request_id, "parameters": None,
                "outputs": [{**output, "parameters": None} for output in outputs]}

    def _raise_unfinished(self, unfinished, total: int) -> None:
        detail = "; ".join(
            f"{rid} {record['status']}"
            + (f" ({record['detail']})" if record.get("detail") else "")
            + (f": {record['error']['message']}" if record.get("error") else "")
            for rid, record in unfinished[:5])
        if all(record["status"] in _TRANSIENT for _, record in unfinished):
            raise HTTPException(503, f"[{self.name}] {len(unfinished)} of {total} request(s) did not finish in time: {detail}")
        raise HTTPException(500, f"[{self.name}] {len(unfinished)} of {total} internal request(s) failed: {detail}")

    def _now(self) -> int:
        return self.node.clock()


def build_models(node, config, *, require_served=True) -> dict[str, ServedModel]:
    """为每个声明了 served 的 binding 建一个 V2 模型。"""
    served = [binding for binding in config.bindings if binding.served]
    if require_served and not served:
        raise ValueError("no binding declares a served model; add a 'served' object to a binding")
    return {binding.served["name"]: ServedModel(node, binding) for binding in served}
