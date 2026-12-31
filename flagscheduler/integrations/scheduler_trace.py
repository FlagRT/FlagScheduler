"""引擎选中记录：vLLM 调度器每个调度步实际选中了哪些请求（纯标准库）。

调度器运行在 vLLM 引擎核心子进程里，记录要跨进程回到 FlagScheduler，因此落到
JSONL 文件：环境变量 ``FLAGSCHEDULER_SCHEDULER_TRACE`` 指定路径，未设置则不记录。
只记确有新选中或恢复的调度步，每步一行：

    {"ts", "seq", "event": "engine_selected", "scheduler", "decision",
     "admitted": [{"request_id", "new_tokens"}],   # 该步新选中的请求，按引擎选中顺序
     "resumed": [...],                              # 该步恢复的被抢占请求
     "waiting_before", "running_after", "token_budget"}

"引擎选中"取自原生 ``Scheduler.schedule()`` 的返回值（``scheduled_new_reqs``），
是引擎真实做出的选择，不是 FlagScheduler 外层队列的顺序，也不是响应顺序。
"""
from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import threading
import time

TRACE_ENV = "FLAGSCHEDULER_SCHEDULER_TRACE"


class SchedulerTrace:
    def __init__(self, path: str | None, *, scheduler: str, decision: str,
                 keep: int = 4096) -> None:
        self.path = path
        self.scheduler = scheduler
        self.decision = decision
        self._seq = 0
        self._lock = threading.Lock()
        self._file = None
        self.records: deque[dict] = deque(maxlen=keep)  # 引擎核心进程内的内存副本

    @classmethod
    def from_env(cls, *, scheduler: str, decision: str) -> "SchedulerTrace":
        return cls(os.environ.get(TRACE_ENV) or None, scheduler=scheduler, decision=decision)

    @property
    def enabled(self) -> bool:
        return self._file is not None

    def open(self) -> None:
        if self.path and self._file is None:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            self._file = open(self.path, "a", encoding="utf-8")  # noqa: SIM115 - 跨进程追加写

    def record(self, output, **fields) -> dict | None:
        """记录一个调度步的选中结果；没有新选中/恢复时返回 None。"""
        admitted = [{"request_id": data.req_id,
                     "new_tokens": output.num_scheduled_tokens.get(data.req_id)}
                    for data in output.scheduled_new_reqs]
        resumed = sorted(getattr(getattr(output, "scheduled_cached_reqs", None),
                                 "resumed_req_ids", None) or ())
        if not admitted and not resumed:
            return None
        self._seq += 1
        event = {"ts": time.time(), "seq": self._seq, "event": "engine_selected",
                 "scheduler": self.scheduler, "decision": self.decision,
                 "admitted": admitted, "resumed": resumed, **fields}
        self.records.append(event)
        if self._file is not None:
            with self._lock:
                self._file.write(json.dumps(event, ensure_ascii=False) + "\n")
                self._file.flush()
        return event

    def close(self) -> None:
        if self._file is not None:
            with self._lock:
                self._file.close()
                self._file = None


def read_trace(path, offset: int = 0) -> tuple[list[dict], int]:
    """从 ``offset`` 起读取完整行；返回（事件列表，新的偏移）。半行留到下次。"""
    events: list[dict] = []
    try:
        with open(path, "rb") as source:
            source.seek(offset)
            chunk = source.read()
    except FileNotFoundError:
        return events, offset
    end = chunk.rfind(b"\n")
    if end < 0:
        return events, offset
    for line in chunk[:end].decode("utf-8").splitlines():
        if line.strip():
            events.append(json.loads(line))
    return events, offset + end + 1
