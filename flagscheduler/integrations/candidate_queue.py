"""引擎等待队列的候选选择——FlagScheduler 改变的唯一一项 vLLM 调度决策。

vLLM V1 调度器在每个调度步里反复 ``peek_request()`` / ``pop_request()`` 取等待
队列的**队头**（FCFS 按到达序；priority 策略按 (priority, arrival_time,
request_id)），再对取出的请求做 token 预算、KV cache 分配、max_num_seqs、LoRA
等约束检查。本模块只替换"下一个被取出的请求是谁"：

    同一优先级的等待候选中，优先取剩余 prefill token 最少的那条；并列时保持
    原生顺序。

其余一切（预算、KV、抢占、chunked prefill、阻塞状态跳过）都留在原生
``Scheduler.schedule()`` 里，对被选中的请求照常执行——约束没有被复制，也就
不会被改写。

本模块不 import vLLM，只依赖请求对象的四个属性（request_id / priority /
num_tokens / num_computed_tokens）与原生队列的 RequestQueue 接口，可以脱离
vLLM 做单元测试。
"""
from __future__ import annotations

from collections import deque
from typing import Callable

POLICY_NAME = "shortest_remaining_first"
NATIVE_POLICY_NAME = "native_order"


def remaining_tokens(request) -> int:
    """尚需调度的 token 数；等待中的新请求即 prompt 长度。"""
    return request.num_tokens - request.num_computed_tokens


def choose_shortest_remaining(candidates: list, *, by_priority: bool):
    """从按原生顺序排列的等待候选中选出下一个被取出的请求。

    ``candidates[0]`` 就是原生调度会取的队头。``by_priority=True``（vLLM 的
    priority 策略）时只在队头所在优先级内选择，低优先级请求永远不会越过更高
    优先级；``False``（FCFS）时原生本身不看优先级，全部候选同级。
    """
    head = candidates[0]
    peers = candidates if not by_priority else [
        c for c in candidates if c.priority == head.priority]
    best, best_key = head, remaining_tokens(head)
    for candidate in peers[1:]:
        key = remaining_tokens(candidate)
        if key < best_key:  # 严格小于：并列保持原生顺序
            best, best_key = candidate, key
    return best


def choose_native_head(candidates: list, *, by_priority: bool):
    """对照模式：始终取原生队头（决策与原生调度相同，只多一份选中记录）。"""
    return candidates[0]


CHOOSERS = {POLICY_NAME: choose_shortest_remaining, NATIVE_POLICY_NAME: choose_native_head}


class CandidateQueue:
    """包住原生等待队列：peek / pop 返回按策略选出的请求，其余操作原样委托。

    保持不变的原生语义：
    - ``prepend_request``（请求被抢占后回到等待队列）在 FCFS 策略下仍是"优先
      恢复"——被 prepend 的请求排在全部候选之前，顺序与原生 ``appendleft`` 一致；
      priority 策略下原生没有队首概念，照旧参与排序。
    - ``skipped_waiting`` 队列不由本类包装：阻塞状态（结构化输出、远端 KV、
      流式输入）的请求仍按原生逻辑优先处理。
    """

    def __init__(self, native, *, by_priority: bool,
                 chooser: Callable = choose_shortest_remaining):
        self._native = native
        self._by_priority = by_priority
        self._chooser = chooser
        self._chosen = None
        self._resume_first: deque = deque()

    @property
    def native(self):
        return self._native

    # —— 被改变的两个操作 ——
    def peek_request(self):
        if self._resume_first:
            return self._resume_first[0]
        if self._chosen is None:
            candidates = list(self._native)
            if not candidates:
                raise IndexError("peek from an empty queue")
            self._chosen = self._chooser(candidates, by_priority=self._by_priority)
        return self._chosen

    def pop_request(self):
        request = self.peek_request()
        if self._resume_first:
            self._resume_first.popleft()
        else:
            self._chosen = None
        self._native.remove_request(request)
        return request

    # —— 原样委托（仅维护候选缓存与"优先恢复"名单）——
    def add_request(self, request) -> None:
        self._chosen = None
        self._native.add_request(request)

    def prepend_request(self, request) -> None:
        self._chosen = None
        if not self._by_priority:
            self._resume_first.appendleft(request)
        self._native.prepend_request(request)

    def prepend_requests(self, requests) -> None:
        self._chosen = None
        if not self._by_priority:
            self._resume_first.extendleft(requests)  # 与原生 extendleft 同序
        self._native.prepend_requests(requests)

    def remove_request(self, request) -> None:
        self._chosen = None
        self._forget(request)
        self._native.remove_request(request)

    def remove_requests(self, requests) -> None:
        self._chosen = None
        for request in requests:
            self._forget(request)
        self._native.remove_requests(requests)

    def _forget(self, request) -> None:
        try:
            self._resume_first.remove(request)
        except ValueError:
            pass

    def __bool__(self) -> bool:
        return bool(self._native)

    def __len__(self) -> int:
        return len(self._native)

    def __iter__(self):
        return iter(self._native)
