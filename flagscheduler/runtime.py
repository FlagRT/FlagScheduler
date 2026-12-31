"""Persistent, single-node event loop; no model/framework assumptions.

Blocking backends run one batch at a time in a worker thread so new requests
can arrive while the device executes. Engine backends (``submit`` +
``max_inflight``) receive a bounded window of concurrent candidates instead of
closed batches. Planner mutations are confined to the event loop.

派发边界：一个已接纳请求依次经过三个节点侧阶段
------------------------------------------------
queued     已接纳：仍在 Planner 队列里。
selected   组批器已选中：Planner 已发出包含它的 BatchPlan，尚未提交后端。
submitted  已提交后端：同步后端已进入 execute()；引擎后端已把请求交给引擎。
``engine_selected`` 是 submitted 之后的观测事件（引擎调度器真正选中它执行），
由后端上报，不改变节点侧状态机。

- queued：取消即从 Planner 移除并记 cancelled；deadline 到期由 sweep 记 timed_out。
- selected：取消或到期同样**不会到达后端**——提交前逐条复查，过滤后才调用后端；
  整批都被过滤时后端一次也不会被调用。
- submitted：取消不能撤回已交给后端的工作。后端实现 ``abort(request_id)`` 时发出
  中止请求（引擎对尚未选中的请求不再执行；对已选中的在当前步结束后释放，不做
  步内中断），否则只能等执行结束后丢弃结果。两种情况都记 cancelled，detail 写明
  实际发生了哪一种。客户端断开不等于设备停止执行。
- stop() 排空阶段：不做超期收割（已接纳请求一律执行完），但"派发前取消"仍生效。
"""
from __future__ import annotations

import asyncio
from collections import Counter, OrderedDict, deque
from collections.abc import Sequence
from dataclasses import dataclass, field
import json
import time

from dynamic_batching.errors import BatchCoordinatorError
from dynamic_batching.types import BatchRequest
from .backends import create_backend
from .config import NodeConfig
from .contracts import ExecutionInput, Request, RequestAborted, positive_int
from .execution import InstanceRegistry
from .observe import EventBus, MetricsWindows
from .planner import build_planner

QUEUED = "queued"
SELECTED = "selected"
SUBMITTED = "submitted"

CANCELLED_BEFORE_SUBMISSION = "cancelled after batcher selection, before backend submission"
EXPIRED_BEFORE_SUBMISSION = "deadline exceeded after batcher selection, before backend submission"
ABORTED_AFTER_CANCEL = "aborted by backend after cancel; result discarded"
DISCARDED_AFTER_EXECUTION = "discarded after execution"
ENGINE_POLL_S = 0.05  # 在途候选存在时读取引擎选中记录的间隔（秒）


@dataclass
class _Pending:
    request: Request
    future: asyncio.Future
    arrival: int
    deadline: int | None
    dispatched_at: int | None = None
    cancel_requested: bool = False
    engine_selected_at: int | None = None
    selection: "_Selection | None" = None


@dataclass
class _Selection:
    """组批器已选中的请求组：一个 BatchPlan，或它被引擎候选窗口切分出的一段。"""

    batch_id: str
    binding: str
    reason: str
    token_lengths: dict[str, int]
    request_ids: list[str]  # 尚未提交的部分（可变）
    created_mono_ns: int
    submitted: list[str] = field(default_factory=list)
    submitted_at: int | None = None
    submitted_cost: int = 0
    outstanding: int = 0
    closed: bool = False
    engine: bool = False


class NodeRuntime:
    """Application API for CLI, HTTP transport and future TUI.

    Terminal states (v0.2.0): completed / failed / timed_out / cancelled.
    - slo_ms is enforced before the backend is called: queued and selected
      deadlines wake the runtime, and expired requests are recorded timed_out
      without reaching the backend.
    - cancel(): queued and selected requests are removed and recorded cancelled
      without reaching the backend. Already-submitted ones are not preempted:
      a backend with abort() has the stop requested, otherwise execution simply
      finishes; in both cases the result is discarded and the request recorded
      cancelled. Client future/disconnect cancellation alone never changes an
      accepted request's state.
    At-most-once execution is per accepted ID in the active set + bounded
    result window, within this process only; this is not durable exactly-once
    delivery. submit/cancel must be called on the node event loop thread.
    """
    def __init__(self, config: NodeConfig, *, backend_factory=create_backend,
                 clock=time.monotonic_ns, event_log: str | None = None):
        self.config = config
        self.clock = clock
        self.bindings = {binding.id: binding for binding in config.bindings}
        self.planner = build_planner(config, clock=clock)
        self.backends = {}
        self._engine: dict[str, int] = {}
        try:
            for binding in config.bindings:
                backend = backend_factory(binding)
                self.backends[binding.id] = backend
                if callable(getattr(backend, "submit", None)):
                    limit = getattr(backend, "max_inflight", None)
                    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
                        raise ValueError(f"engine backend {binding.id!r} must declare max_inflight >= 1")
                    self._engine[binding.id] = limit
        except Exception:
            for backend in self.backends.values():
                backend.close()
            raise
        self.instances = InstanceRegistry()
        for binding in config.bindings:
            self.instances.register(binding.id, self.backends[binding.id])
        self._active: dict[str, _Pending] = {}
        self._history = OrderedDict()
        self._events = deque(maxlen=256)
        # 派发边界：selected 登记表、同步执行队列、引擎候选窗口与在途计数。
        self._selected: dict[str, _Selection] = {}
        self._sync_queue: deque[_Selection] = deque()
        self._held: dict[str, deque[_Selection]] = {b.id: deque() for b in config.bindings}
        self._inflight: Counter = Counter()
        self._sync_task: asyncio.Task | None = None
        self._sync_error: BaseException | None = None
        self._watchers: set[asyncio.Task] = set()
        self._flushed = False
        self._split = 0
        self._wake = asyncio.Event()
        self._task = None
        self._loop = None
        self._accepting = False
        self._closing = False
        self._closed = False
        self.completed = 0
        self.failed = 0
        self.cancelled = 0
        self.timed_out = 0
        self.metrics = MetricsWindows()
        self.events = EventBus(sink_path=event_log)

    async def start(self):
        if self._task is not None or self._closed:
            raise ValueError("runtime cannot be started twice")
        self._loop = asyncio.get_running_loop()
        self._accepting = True
        self._task = asyncio.create_task(self._run(), name="flagscheduler-worker")

    def submit(self, request: Request) -> asyncio.Future:
        return self.submit_many([request])[0]

    def submit_many(self, requests: Sequence[Request]) -> list[asyncio.Future]:
        """Admit every request or leave the planner and runtime unchanged."""
        if not self._accepting:
            raise ValueError("node is not accepting requests")
        ids = set()
        for request in requests:
            if request.binding not in self.bindings:
                raise ValueError(f"unknown binding: {request.binding}")
            rid = request.request_id
            if rid in ids or rid in self._active or rid in self._history:
                raise ValueError(f"duplicate request_id: {rid} was already used")
            ids.add(rid)
        if len(self._active) + len(requests) > self.config.max_pending:
            raise OverflowError("node queue capacity reached")
        if not requests:
            return []
        enqueue_many = getattr(self.planner, "submit_many", None)
        if len(requests) > 1 and not callable(enqueue_many):
            raise ValueError("configured planner does not support atomic multi-request admission")
        loop = asyncio.get_running_loop()
        costs = [positive_int(self.backends[request.binding].count_cost(request.payload), "request cost")
                 for request in requests]
        now = self.clock()
        entries = []
        for request, cost in zip(requests, costs):
            deadline = None if request.slo_ms is None else now + int(request.slo_ms * 1e6)
            entries.append(BatchRequest(
                request_id=request.request_id, model_id=request.binding,
                model_version=self.bindings[request.binding].model_version, execution_profile=request.binding,
                input_token_count=cost, payload_ref=request.payload, arrival_mono_ns=now,
                priority=request.priority, deadline_mono_ns=deadline,
            ))
        try:
            if len(entries) == 1:
                self.planner.submit(entries[0])
            else:
                enqueue_many(entries)
        except BatchCoordinatorError as exc:
            raise ValueError(str(exc)) from exc
        futures = []
        for request, entry in zip(requests, entries):
            future = loop.create_future()
            futures.append(future)
            self._active[request.request_id] = _Pending(request, future, now, entry.deadline_mono_ns)
            self.events.emit("request_accepted", request_id=request.request_id,
                             binding=request.binding, priority=request.priority,
                             cost=entry.input_token_count, at_mono_ns=now)
        self._wake.set()
        return futures

    def stage(self, request_id: str) -> str | None:
        """节点侧阶段：queued / selected / submitted；已终态或未知返回 None。"""
        if request_id in self._selected:
            return SELECTED
        entry = self._active.get(request_id)
        if entry is None:
            return None
        return SUBMITTED if entry.dispatched_at is not None else QUEUED

    def is_accepting(self) -> bool:
        """是否还在接纳新请求（start 之后、stop 之前）。协议层据此判断是否就绪。"""
        return bool(self._accepting)

    def cancel(self, request_id: str) -> dict:
        """全链路取消，语义按请求当前阶段区分。

        queued   ：从 Planner 移除，立即 cancelled，不执行。
        selected ：组批器已选中但尚未提交后端——确定不会到达后端，立即 cancelled。
        submitted：已提交后端，不撤回设备工作。后端实现 abort(request_id) 时发出中止
                   请求并返回 abort_requested=True；否则只能在执行结束后丢弃结果。
        已处终态的 ID 返回其终态（幂等观察），未知 ID 显式报错。
        """
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("request_id must be a nonempty string")
        if request_id not in self._active:
            record = self._history.get(request_id)
            if record is not None:
                return {"schema_version": 1, "request_id": request_id,
                        "status": record["status"], "detail": "already terminal"}
            raise ValueError(f"unknown request_id: {request_id}")
        if request_id in self._selected:
            self._active[request_id].cancel_requested = True
            self.events.emit("request_cancel_requested", request_id=request_id,
                             outcome="cancelled_before_submission",
                             at_mono_ns=self.clock())
            self._finish(request_id, status="cancelled", detail=CANCELLED_BEFORE_SUBMISSION)
            return {"schema_version": 1, "request_id": request_id, "status": "cancelled"}
        remover = getattr(self.planner, "cancel", None)
        removed = bool(remover(request_id)) if callable(remover) else False
        abort = getattr(self.backends[self._active[request_id].request.binding], "abort", None)
        abort_requested = bool(abort(request_id)) if (callable(abort) and not removed) else False
        self.events.emit("request_cancel_requested", request_id=request_id,
                         outcome=("removed" if removed else
                                  "abort_requested" if abort_requested else "cancel_pending"),
                         at_mono_ns=self.clock())
        if removed:
            self._finish(request_id, status="cancelled",
                         detail="cancelled before dispatch")
            return {"schema_version": 1, "request_id": request_id,
                    "status": "cancelled"}
        self._active[request_id].cancel_requested = True
        return {"schema_version": 1, "request_id": request_id,
                "status": "cancel_pending", "abort_requested": abort_requested}

    def notify_engine_event(self, kind: str, **fields) -> None:
        """后端线程 → 节点事件循环的线程安全事件入口（engine_selected 等）。"""
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        loop.call_soon_threadsafe(self._apply_engine_event, kind, fields)

    def _apply_engine_event(self, kind: str, fields: dict) -> None:
        now = self.clock()
        for rid in fields.get("request_ids", ()):
            entry = self._active.get(rid)
            if entry is not None and entry.dispatched_at is not None and entry.engine_selected_at is None:
                entry.engine_selected_at = now
            elif entry is None and rid in self._history:
                self._history[rid]["engine_selected"] = True
        self.events.emit(kind, at_mono_ns=now, **fields)

    def snapshot(self) -> dict:
        stages = {QUEUED: 0, SELECTED: len(self._selected), SUBMITTED: 0}
        for rid, entry in self._active.items():
            if rid not in self._selected:
                stages[SUBMITTED if entry.dispatched_at is not None else QUEUED] += 1
        return {"schema_version": 1, "state": "accepting" if self._accepting else (
                    "closed" if self._closed else "draining"),
                "active": len(self._active), "queued": self.planner.pending_count,
                "stages": stages,
                "inflight": {binding_id: self._inflight[binding_id] for binding_id in self._engine},
                "max_pending": self.config.max_pending,
                "completed": self.completed, "failed": self.failed,
                "cancelled": self.cancelled, "timed_out": self.timed_out,
                "result_history": len(self._history), "planner": self.config.planner,
                "bindings": [{"id": b.id, "model": b.model, "backend": b.backend,
                              "model_version": b.model_version,
                              "max_inflight": self._engine.get(b.id),
                              "scheduler": getattr(self.backends[b.id], "scheduler_info", None),
                              "device": getattr(self.backends[b.id], "device_info", None),
                              "instance": (self.instances.get(b.id).snapshot()
                                           if self.instances.get(b.id) else None),
                              "verification": "mock-only" if b.backend == "mock" else "requires-device-validation"}
                             for b in self.bindings.values()],
                "recent_batches": list(self._events),
                "recent_events": self.events.recent(128),
                "metrics": self.metrics.summary(),
                "slo": "slo_ms enforced before backend submission (queued + selected); no execution preemption"}

    def result(self, request_id: str) -> dict | None:
        entry = self._active.get(request_id)
        if entry is not None:
            value = {"schema_version": 1, "request_id": request_id,
                     "status": "pending", "stage": self.stage(request_id)}
            if entry.dispatched_at is not None:
                value["queue_ms"] = (entry.dispatched_at - entry.arrival) / 1e6
            if entry.engine_selected_at is not None:
                value["engine_selected"] = True
            return value
        return self._history.get(request_id)

    async def stop(self):
        if self._closed:
            return
        self._accepting = False
        self._closing = True
        self._wake.set()
        try:
            if self._task:
                await self._task
        finally:
            for backend in self.backends.values():
                await asyncio.to_thread(backend.close)
            self.events.close()
            self._closed = True

    def dispose(self) -> None:
        """进程退出前的同步兜底：不经事件循环直接关闭后端。

        用于服务进程已经停止、而排空没有来得及完成的情况（例如超出优雅退出宽限期）。
        已经 stop() 过的运行时不受影响。
        """
        if self._closed:
            return
        for backend in self.backends.values():
            try:
                backend.close()
            except Exception:
                pass
        self.events.close()
        self._closed = True

    def _finish(self, rid: str, *, value=None, error: Exception | None = None,
                status: str | None = None, detail: str | None = None):
        pending = self._active.pop(rid)
        self._deselect(rid)
        if status is None:
            status = "failed" if error else "completed"
        record = {"schema_version": 1, "request_id": rid, "binding": pending.request.binding,
                  "status": status,
                  "elapsed_ms": (self.clock() - pending.arrival) / 1e6}
        if pending.dispatched_at is not None:
            record["queue_ms"] = (pending.dispatched_at - pending.arrival) / 1e6
            record["execution_ms"] = (self.clock() - pending.dispatched_at) / 1e6
        if pending.engine_selected_at is not None:
            record["engine_selected"] = True
        if detail:
            record["detail"] = detail
        if error:
            self.failed += 1
            record["error"] = {"type": type(error).__name__, "message": str(error)}
        elif status == "completed":
            self.completed += 1
            record["output"] = value
        elif status == "cancelled":
            self.cancelled += 1
        elif status == "timed_out":
            self.timed_out += 1
        self._history[rid] = record
        while len(self._history) > self.config.result_history:
            self._history.popitem(last=False)
        self.metrics.observe_request(
            pending.request.binding, status,
            queue_ms=record.get("queue_ms"),
            execution_ms=record.get("execution_ms"),
            e2e_ms=record.get("elapsed_ms"))
        self.events.emit("request_finished", request_id=rid,
                         binding=pending.request.binding, status=status,
                         at_mono_ns=self.clock())
        if pending.selection is not None:
            if pending.selection.engine:
                self._inflight[pending.selection.binding] -= 1
                self._wake.set()
            self._selection_terminal(pending.selection)
        # Deliver a structured error as a normal result so disconnects do not
        # leave unobserved future exceptions. Every accepted ID has a terminal state.
        if not pending.future.done():
            pending.future.set_result(record)

    def _deselect(self, rid: str) -> None:
        selection = self._selected.pop(rid, None)
        if selection is not None:
            selection.token_lengths.pop(rid, None)
            if rid in selection.request_ids:
                selection.request_ids.remove(rid)

    def _select(self, plan) -> None:
        """组批器取出一批：登记为 selected，此后取消/到期都在提交前复查。"""
        pending = [self._active[rid] for rid in plan.request_ids]
        binding_id = pending[0].request.binding
        if any(p.request.binding != binding_id for p in pending):
            raise ValueError("planner emitted incompatible bindings")
        selection = _Selection(
            batch_id=plan.batch_id, binding=binding_id, reason=plan.dispatch_reason,
            token_lengths=dict(zip(plan.request_ids, plan.token_lengths)),
            request_ids=list(plan.request_ids), created_mono_ns=plan.created_mono_ns,
            engine=binding_id in self._engine)
        for rid in selection.request_ids:
            self._selected[rid] = selection
        self.events.emit("batch_selected", batch_id=plan.batch_id, binding=binding_id,
                         request_ids=list(plan.request_ids), size=len(plan.request_ids),
                         reason=plan.dispatch_reason, at_mono_ns=self.clock())
        if selection.engine:
            self._held[binding_id].append(selection)
        else:
            self._sync_queue.append(selection)

    def _admit(self, selection: _Selection, now: int) -> list[str]:
        """提交前复查：已终态或已过期的请求不交给后端。排空阶段不查期限。"""
        keep = []
        for rid in list(selection.request_ids):
            entry = self._active.get(rid)
            if entry is None:
                self._deselect(rid)
            elif not self._closing and entry.deadline is not None and entry.deadline < now:
                self._finish(rid, status="timed_out", detail=EXPIRED_BEFORE_SUBMISSION)
            else:
                keep.append(rid)
        return keep

    def _mark_submitted(self, selection: _Selection, pending: list[_Pending], now: int) -> None:
        for entry in pending:
            rid = entry.request.request_id
            entry.dispatched_at = now
            entry.selection = selection
            selection.submitted.append(rid)
            selection.submitted_cost += selection.token_lengths.get(rid, 0)
            selection.outstanding += 1
            self._deselect(rid)
        if selection.submitted_at is None:
            selection.submitted_at = now

    def _selection_terminal(self, selection: _Selection) -> None:
        if selection.closed:
            return
        selection.outstanding -= 1
        if selection.outstanding > 0 or not selection.submitted:
            return
        selection.closed = True
        execution_ms = (self.clock() - selection.submitted_at) / 1e6
        self._events.append({"batch_id": selection.batch_id, "binding": selection.binding,
                             "request_ids": list(selection.submitted),
                             "size": len(selection.submitted),
                             "total_cost": selection.submitted_cost, "reason": selection.reason,
                             "execution_ms": execution_ms})
        self.metrics.observe_batch(
            selection.binding, len(selection.submitted),
            len(selection.submitted) / self.bindings[selection.binding].policy["max_batch_size"])
        self.events.emit("batch_finished", batch_id=selection.batch_id,
                         binding=selection.binding, size=len(selection.submitted),
                         reason=selection.reason, execution_ms=execution_ms,
                         at_mono_ns=self.clock())
        if selection.engine:
            instance = self.instances.get(selection.binding)
            if instance is not None:
                instance.release(execution_ms)

    def _sweep_deadlines(self, now: int) -> None:
        """排队超期收割：deadline 已过的 queued 与 selected 请求记 timed_out，不再执行。

        自定义 Planner 未实现 sweep_expired 时优雅跳过（不改变其行为）。
        stop() 排空阶段不调用本方法：已接纳请求一律执行完（口径见架构文档）。
        """
        sweeper = getattr(self.planner, "sweep_expired", None)
        if callable(sweeper):
            for rid in sweeper(now):
                if rid in self._active:
                    self._finish(rid, status="timed_out",
                                 detail="queue deadline exceeded (slo_ms)")
        for rid in list(self._selected):
            entry = self._active.get(rid)
            if entry is not None and entry.deadline is not None and entry.deadline < now:
                self._finish(rid, status="timed_out", detail=EXPIRED_BEFORE_SUBMISSION)

    def _ready_work(self) -> bool:
        if self._sync_queue and (self._sync_task is None or self._sync_task.done()):
            return True
        return any(self._held[binding_id] and self._inflight[binding_id] < limit
                   for binding_id, limit in self._engine.items())

    def _start_next_sync(self) -> None:
        task = self._sync_task
        if task is not None and not task.done():
            return
        if not self._sync_queue:
            return
        selection = self._sync_queue.popleft()
        task = asyncio.create_task(self._execute_selection(selection), name=selection.batch_id)
        task.add_done_callback(self._sync_done)
        self._sync_task = task

    def _sync_done(self, task) -> None:
        if not task.cancelled() and task.exception() is not None:
            self._sync_error = task.exception()
        self._wake.set()

    async def _execute_selection(self, selection: _Selection) -> None:
        rids = self._admit(selection, self.clock())
        if not rids:
            return
        await self._run_backend(selection, [self._active[rid] for rid in rids])

    async def _run_backend(self, selection: _Selection, pending: list[_Pending]) -> None:
        binding_id = selection.binding
        start = self.clock()
        self._mark_submitted(selection, pending, start)
        ids = [p.request.request_id for p in pending]
        self.events.emit("batch_dispatched", batch_id=selection.batch_id, binding=binding_id,
                         request_ids=ids, size=len(ids), reason=selection.reason,
                         at_mono_ns=start)
        inputs = [ExecutionInput(p.request.request_id, p.request.payload, p.request.priority,
                                 p.deadline, p.request.metadata) for p in pending]
        instance = self.instances.get(binding_id)
        if instance is not None:
            instance.acquire()
        try:
            outputs = await asyncio.to_thread(self.backends[binding_id].execute, inputs)
            mapped = {}
            expected = set(ids)
            for output in outputs:
                if output.request_id not in expected or output.request_id in mapped:
                    raise ValueError("backend returned an unknown or duplicate result ID")
                mapped[output.request_id] = output.value
            if mapped.keys() != expected:
                raise ValueError("backend omitted result IDs")
            json.dumps(mapped, allow_nan=False)
            for p in pending:
                rid = p.request.request_id
                if rid not in self._active:
                    continue
                # 执行已照常完成（无设备抢占）；同步后端的已提交取消只能丢弃结果。
                if p.cancel_requested:
                    self._finish(rid, status="cancelled", detail=DISCARDED_AFTER_EXECUTION)
                else:
                    self._finish(rid, value=mapped[rid])
        except Exception as exc:
            # No implicit retries: a partially executed batch cannot safely be
            # replayed without an idempotency contract supplied by its backend.
            for p in pending:
                if p.request.request_id in self._active:
                    self._finish(p.request.request_id, error=exc)
        finally:
            if instance is not None:
                instance.release((self.clock() - start) / 1e6)

    async def _pump(self) -> None:
        """把 selected 请求交给引擎后端，在途数不超过各 binding 的 max_inflight。"""
        for binding_id, limit in self._engine.items():
            queue = self._held[binding_id]
            while queue:
                capacity = limit - self._inflight[binding_id]
                if capacity <= 0:
                    break
                await self._hand_over(queue, queue[0], capacity)

    async def _hand_over(self, queue: deque, selection: _Selection, capacity: int) -> None:
        now = self.clock()
        rids = self._admit(selection, now)
        if not rids:
            if not selection.request_ids:
                queue.popleft()
            return
        take, rest = rids[:capacity], rids[capacity:]
        if rest:
            # 候选窗口容量不足：切出一段提交，其余保持 selected 等待容量。
            self._split += 1
            chunk = _Selection(batch_id=f"{selection.batch_id}#{self._split}",
                               binding=selection.binding, reason=selection.reason,
                               token_lengths={}, request_ids=[],
                               created_mono_ns=selection.created_mono_ns, engine=True)
            for rid in take:
                chunk.token_lengths[rid] = selection.token_lengths.pop(rid)
                chunk.request_ids.append(rid)
                self._selected[rid] = chunk
            selection.request_ids = rest
            target = chunk
        else:
            target = selection
            queue.popleft()
        binding_id = selection.binding
        pending = [self._active[rid] for rid in take]
        self._mark_submitted(target, pending, now)
        self._inflight[binding_id] += len(pending)
        instance = self.instances.get(binding_id)
        if instance is not None:
            instance.acquire()
        ids = [p.request.request_id for p in pending]
        self.events.emit("batch_dispatched", batch_id=target.batch_id, binding=binding_id,
                         request_ids=ids, size=len(ids), reason=target.reason, at_mono_ns=now)
        inputs = [ExecutionInput(p.request.request_id, p.request.payload, p.request.priority,
                                 p.deadline, p.request.metadata) for p in pending]
        try:
            futures = await self.backends[binding_id].submit(inputs)
            if not isinstance(futures, dict) or set(futures) != set(ids):
                raise ValueError("engine backend must return one future per submitted request ID")
        except (Exception, asyncio.CancelledError) as exc:
            if isinstance(exc, asyncio.CancelledError):
                if asyncio.current_task().cancelling():
                    raise
                exc = RuntimeError("engine submission was cancelled")
            for rid in ids:
                if rid in self._active:
                    self._finish(rid, error=exc)
            return
        for rid, future in futures.items():
            self._spawn_watcher(rid, future)

    def _spawn_watcher(self, rid: str, future) -> None:
        task = asyncio.create_task(self._watch(rid, future), name=rid)
        self._watchers.add(task)
        task.add_done_callback(self._watchers.discard)

    async def _watch(self, rid: str, future) -> None:
        try:
            value = await future
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling():
                raise
            entry = self._active.get(rid)
            if entry is not None:
                if entry.cancel_requested:
                    self._finish(rid, status="cancelled", detail=ABORTED_AFTER_CANCEL)
                else:
                    self._finish(rid, error=RuntimeError("engine result future was cancelled"))
        except RequestAborted:
            if rid in self._active:
                self._finish(rid, status="cancelled", detail=ABORTED_AFTER_CANCEL)
        except Exception as exc:
            if rid in self._active:
                self._finish(rid, error=exc)
        else:
            entry = self._active.get(rid)
            if entry is not None:
                try:
                    json.dumps(value, allow_nan=False)
                except (TypeError, ValueError) as exc:
                    self._finish(rid, error=exc)
                else:
                    # 引擎已执行完（无步内抢占）；未发出中止的已提交取消只能丢弃结果。
                    if entry.cancel_requested:
                        self._finish(rid, status="cancelled", detail=DISCARDED_AFTER_EXECUTION)
                    else:
                        self._finish(rid, value=value)

    async def _run(self):
        try:
            while True:
                self._wake.clear()
                now = self.clock()
                self._drain_engine_events()
                busy = self._sync_task is not None and not self._sync_task.done()
                engine_only = busy and self.config.planner == "batch-coordinator"
                if not self._closing:
                    self._sweep_deadlines(now)
                    if engine_only:
                        plans = self.planner.poll_ready(now, model_ids=self._engine)
                    else:
                        plans = self.planner.poll_ready(now) if not busy or self._engine else []
                elif not self._flushed:
                    self._flushed = True
                    plans = self.planner.flush()
                else:
                    plans = []
                for plan in plans:
                    self._select(plan)
                self._start_next_sync()
                await self._pump()
                if self._sync_error is not None:
                    raise self._sync_error
                if self._closing and not self._active:
                    break
                if self._ready_work():
                    continue
                next_wakeup = (self.planner.next_wakeup_mono_ns(model_ids=self._engine)
                               if engine_only else self.planner.next_wakeup_mono_ns())
                if not self._closing:
                    # Planner 已移出 selected 请求，即使后端忙也要按这些期限唤醒。
                    for rid in self._selected:
                        deadline = self._active[rid].deadline
                        if deadline is not None and (next_wakeup is None or deadline < next_wakeup):
                            next_wakeup = deadline
                timeout = None if next_wakeup is None else max((next_wakeup - self.clock()) / 1e9, 0.0001)
                if any(self._inflight.values()):
                    # 有在途候选时定期读取引擎选中记录，使 engine_selected 事件及时进入事件流。
                    timeout = ENGINE_POLL_S if timeout is None else min(timeout, ENGINE_POLL_S)
                try:
                    await asyncio.wait_for(self._wake.wait(), timeout)
                except asyncio.TimeoutError:
                    pass
        except Exception as exc:
            self._accepting = False
            for rid in list(self._active):
                self._finish(rid, error=exc)
            raise

    def _drain_engine_events(self) -> None:
        """把引擎后端新到的选中记录并入事件流（按请求 ID 关联 engine_selected）。"""
        for binding_id in self._engine:
            drainer = getattr(self.backends[binding_id], "drain_engine_events", None)
            if not callable(drainer):
                continue
            for kind, fields in drainer() or ():
                self._apply_engine_event(kind, fields)
