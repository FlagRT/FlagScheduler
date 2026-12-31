"""结构化事件总线：环形缓冲 + 可选 JSONL 文件 sink。

事件是调度归因的数据底座（请求生命周期 / 批次派发），字段必须 JSON
可序列化；sink 写失败只降级（关闭文件并记录），不影响节点主循环。
"""
from __future__ import annotations

import itertools
import json
import logging
from collections import deque
from pathlib import Path

logger = logging.getLogger(__name__)


class EventBus:
    def __init__(self, maxlen: int = 4096, sink_path: str | Path | None = None) -> None:
        self._events: deque[dict] = deque(maxlen=max(1, int(maxlen)))
        self._seq = itertools.count(1)
        self._listeners: list = []
        self._sink = None
        if sink_path is not None:
            try:
                Path(sink_path).parent.mkdir(parents=True, exist_ok=True)
                self._sink = open(sink_path, "a", encoding="utf-8")
            except OSError as exc:
                logger.warning("event sink %s disabled: %s", sink_path, exc)
                self._sink = None

    def subscribe(self, listener) -> None:
        if listener not in self._listeners:
            self._listeners.append(listener)

    def unsubscribe(self, listener) -> None:
        if listener in self._listeners:
            self._listeners.remove(listener)

    def emit(self, kind: str, **fields) -> None:
        event = {"seq": next(self._seq), "kind": kind, **fields}
        self._events.append(event)
        for listener in tuple(self._listeners):
            try:
                listener(event)
            except Exception as exc:  # noqa: BLE001 - 观测监听失败不得影响主循环
                logger.warning("event listener %r failed: %s", listener, exc)
        if self._sink is not None:
            try:
                self._sink.write(json.dumps(event, ensure_ascii=False,
                                            allow_nan=False) + "\n")
                self._sink.flush()
            except (OSError, ValueError) as exc:
                logger.warning("event sink write failed, disabling: %s", exc)
                self.close_sink()

    def recent(self, limit: int = 64) -> list[dict]:
        if limit >= len(self._events):
            return list(self._events)
        return list(self._events)[-limit:]

    def close_sink(self) -> None:
        if self._sink is not None:
            try:
                self._sink.close()
            except OSError:
                pass
            self._sink = None

    def close(self) -> None:
        self.close_sink()
