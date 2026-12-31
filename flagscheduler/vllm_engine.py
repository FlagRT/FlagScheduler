"""vLLM 引擎型后端：请求作为并发候选逐个提交给 vLLM 的 Python 引擎接口。

与 ``vllm-embed``（每个外层批次一次封闭的 ``LLM.embed``：外层决定顺序并等它完成）
不同，本后端把每条请求单独交给 ``AsyncLLM``，FlagScheduler 只控制在途候选数上限
（``max_inflight``）；一步里先执行哪些候选由 vLLM 调度器决定。自定义调度器经
``scheduler_cls`` 在 vLLM 引擎核心进程里加载（见 integrations/vllm_scheduler），
节点进程不转发 HTTP，也不在外层替引擎排序。

- 引擎独占一个线程与事件循环；所有 vLLM 调用都在该循环上执行（同步 ``LLM`` 不是
  线程安全的，这里完全不使用它）。节点事件循环只拿到每请求的 future。
- 取消：已提交的请求通过 ``AsyncLLM.abort`` 请求中止——引擎对尚未选中的请求不再
  执行，对已选中的在当前步结束后释放（不做步内中断）；本后端据此让 future 抛
  ``RequestAborted``。客户端断开本身不触发中止。
- 选中记录：调度器把每个调度步实际选中的请求写入 JSONL（引擎核心子进程），本后端
  跟踪该文件并经 ``drain_engine_events`` 交给节点，用于生命周期观测与验收取证。

本模块顶层不 import vLLM：引擎在后端构造时按需加载，控制面保持纯标准库。
"""
from __future__ import annotations

import asyncio
from collections import deque
import logging
import os
from pathlib import Path
import sys
import threading

from .contracts import RequestAborted, positive_int
from .integrations.scheduler_trace import TRACE_ENV, read_trace

_OPTION_KEYS = {"model_path", "llm_options", "expect_version", "scheduler_state_dir",
                "max_inflight", "trace", "trace_dir"}
_ENV_KEYS = ("TMPDIR", "XDG_CACHE_HOME", "HF_HOME", "VLLM_CACHE_ROOT", "TRITON_CACHE_DIR",
             "TORCHINDUCTOR_CACHE_DIR", "PYTHONDONTWRITEBYTECODE")
_SUBMIT_TIMEOUT_S = 300
_CLOSE_TIMEOUT_S = 180
logger = logging.getLogger(__name__)


def installed_vllm_version() -> str:
    # 调用时取：与 backends/vllm-embed 的既有口径一致，不在导入期绑定实现。
    from importlib.metadata import version
    return version("vllm")


def resolve_scheduler(options: dict, *, mode: str) -> tuple[dict, dict]:
    """决定这次启动用哪个 vLLM 调度器；返回 (catalog 条目, llm_options)。

    显式 ``llm_options.scheduler_cls`` 是一次性覆盖；否则使用 catalog 里保存的选择
    （原生为 Default）。非原生调度器必须精确声明 ``expect_version``，版本不符显式报错。
    """
    from .catalog import SchedulerCatalog

    llm_options = dict(options.get("llm_options", {}))
    if "model" in llm_options:
        raise ValueError("use model_path rather than llm_options.model")
    if llm_options.get("async_scheduling") is not None and not isinstance(
            llm_options["async_scheduling"], bool):
        raise ValueError("async_scheduling must be boolean")
    catalog = SchedulerCatalog(sys.executable, mode=mode,
                               state_dir=options.get("scheduler_state_dir"))
    if "scheduler_cls" in llm_options:
        selected = llm_options["scheduler_cls"]
        choice = next((entry for entry in catalog.view()["scripts"] if (
            entry["default"] if selected is None else entry["class_name"] == selected)), None)
        if choice is None:
            choice = {"id": "explicit", "class_name": selected, "default": False,
                      "plugin_paths": []}
        exact_version = options.get("expect_version")
    else:
        choice = catalog.current()
        exact_version = options.get("expect_version", choice["expect_version"])
        if not choice["default"]:
            llm_options["scheduler_cls"] = choice["class_name"]
    if llm_options.get("scheduler_cls") is not None:
        if exact_version != installed_vllm_version():
            raise ValueError("custom scheduler requires exact expect_version")
    return choice, llm_options


def apply_plugin_environment(choice: dict) -> None:
    """让本次检出对目标解释器及其引擎核心子进程可见；不安装、不改写该环境。"""
    from .deployment import plugin_environment
    execution_env = plugin_environment()
    for key in _ENV_KEYS:
        os.environ[key] = execution_env[key]
    for path in reversed(choice.get("plugin_paths", [])):
        if path not in sys.path:
            sys.path.insert(0, path)
    os.environ["PYTHONPATH"] = plugin_environment(choice.get("plugin_paths", []))["PYTHONPATH"]


def create_engine(model_path: str, llm_options: dict):
    """在本线程里创建 vLLM 异步引擎（阻塞直到引擎核心就绪）。测试可替换本函数。"""
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    from dynamic_batching.vllm_compat import pooling_llm_options
    return AsyncLLM.from_engine_args(AsyncEngineArgs(
        model=model_path, **{**pooling_llm_options(), **llm_options}))


def load_metering_tokenizer(engine):
    """与执行同模型的独立计量 tokenizer（不与引擎线程共用 Rust tokenizer 对象）。"""
    from dynamic_batching.vllm_compat import load_metering_tokenizer as _load
    return _load(engine)


class VllmEngineBackend:
    def __init__(self, binding):
        options = dict(binding.options)
        unknown = options.keys() - _OPTION_KEYS
        if unknown:
            raise ValueError(f"unknown vllm-engine options: {sorted(unknown)}")
        model_path = options.get("model_path")
        if not isinstance(model_path, str) or not model_path:
            raise ValueError("vllm-engine requires explicit model_path")
        self.max_inflight = positive_int(options.get("max_inflight"), "max_inflight")
        trace = options.get("trace", True)
        if not isinstance(trace, bool):
            raise ValueError("trace must be boolean")
        choice, llm_options = resolve_scheduler(options, mode="sync")
        apply_plugin_environment(choice)
        self.scheduler_info = {**choice, "current": True,
                               "labels": (["Default"] if choice["default"] else []) + ["Currently"],
                               "mode": "sync", "selection_scope": "binding configuration at startup",
                               "submission": "per-request candidates",
                               "max_inflight": self.max_inflight}
        self.model_path = model_path
        self._llm_options = llm_options

        # 选中记录文件：先清掉上一次运行的同名文件，再让引擎核心子进程继承该路径。
        self._trace_path = None
        self._trace_offset = 0
        if trace:
            base = Path(options.get("trace_dir") or os.environ.get(
                "FLAGSCHEDULER_STATE_DIR", str(Path.cwd() / ".tmp"))) / "engine-trace"
            self._trace_path = base.resolve() / f"{binding.id}.jsonl"
            self._trace_path.parent.mkdir(parents=True, exist_ok=True)
            self._trace_path.unlink(missing_ok=True)
            os.environ[TRACE_ENV] = str(self._trace_path)
        else:
            os.environ.pop(TRACE_ENV, None)
        self._selections: deque[dict] = deque(maxlen=4096)
        self._trace_lock = threading.Lock()
        self._trace_ids: dict[str, str] = {}
        self._finished_trace_ids: set[str] = set()

        self._engine = None
        self._pending: dict[str, asyncio.Task | None] = {}  # None: 正交给引擎
        self._aborted: set[str] = set()  # 与 _pending 一同由引擎循环维护
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._engine_main, name=f"flagscheduler-engine-{binding.id}",
                                        daemon=True)
        self._ready = threading.Event()
        self._startup_error: BaseException | None = None
        self._thread.start()
        self._ready.wait()
        if self._startup_error is not None:
            raise RuntimeError(f"vLLM engine failed to start: {self._startup_error}") from self._startup_error
        try:
            self.tokenizer = load_metering_tokenizer(self._engine)
        except BaseException:
            self.close()
            raise
        self.max_length = int(getattr(self._engine.model_config, "max_model_len", 0) or 0)
        self.device_info = {"backend": "vllm-engine", "model_path": model_path,
                            "vllm": installed_vllm_version(), "max_model_len": self.max_length}

    # —— 引擎线程 ——
    def _engine_main(self) -> None:
        asyncio.set_event_loop(self._loop)
        try:
            self._engine = create_engine(self.model_path, self._llm_options)
        except BaseException as exc:  # 启动失败要原样带回构造方
            self._startup_error = exc
            self._ready.set()
            self._loop.close()
            return
        self._ready.set()
        try:
            self._loop.run_forever()
        finally:
            self._loop.close()

    def _alive(self) -> bool:
        return self._thread.is_alive() and self._engine is not None

    async def _add(self, item, future, node_loop) -> None:
        from vllm import PoolingParams

        rid = item.request_id
        self._pending[rid] = None
        try:
            # vLLM 的优先级数值越小越先；FlagScheduler 越大越先，这里取负。
            collector = await self._engine.add_request(
                rid, item.payload, PoolingParams(task="embed"), priority=-item.priority)
        except BaseException:
            self._pending.pop(rid)
            self._aborted.discard(rid)
            raise
        if self._trace_path is not None:
            with self._trace_lock:
                self._trace_ids[collector.request_id] = rid
        self._pending[rid] = self._loop.create_task(self._await_output(rid, collector, future, node_loop))
        if rid in self._aborted:
            await self._send_abort(rid)

    async def _await_output(self, request_id, collector, future, node_loop) -> None:
        try:
            while True:
                output = await collector.get()
                if output.finished:
                    break
            values = output.outputs.data.detach().float().cpu().tolist()
            if not values and request_id in self._aborted:  # vLLM 用空张量确认 pooling 中止
                raise RequestAborted(request_id)
            self._deliver(node_loop, future, None, values)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._deliver(node_loop, future, exc, None)
        finally:
            self._pending.pop(request_id, None)
            self._aborted.discard(request_id)
            if self._trace_path is not None:
                with self._trace_lock:
                    self._finished_trace_ids.add(collector.request_id)

    @staticmethod
    def _deliver(node_loop, future, error, value) -> None:
        """引擎线程 → 节点事件循环；节点已关闭时结果无处可投，安静丢弃。"""
        try:
            node_loop.call_soon_threadsafe(VllmEngineBackend._settle, future, error, value)
        except RuntimeError:
            pass

    @staticmethod
    def _settle(future, error, value) -> None:
        if not future.done():
            if error is not None:
                future.set_exception(error)
            else:
                future.set_result(value)

    async def _shutdown(self) -> None:
        if self._pending:
            try:
                await self._engine.abort(list(self._pending))
            except Exception:  # 关闭路径上不再传播
                pass
            watchers = [task for task in self._pending.values() if task is not None]
            for task in watchers:
                task.cancel()
            await asyncio.gather(*watchers, return_exceptions=True)
        self._engine.shutdown()

    # —— 节点事件循环线程 ——
    def count_cost(self, payload):
        if not isinstance(payload, str) or not payload.strip():
            raise ValueError("embedding payload must be nonempty text")
        count = len(self.tokenizer.encode(payload))
        if self.max_length and count > self.max_length:
            raise ValueError("input exceeds model length; no implicit truncation")
        return positive_int(count, "request cost")

    async def submit(self, inputs):
        """把一批候选逐个交给引擎；返回每个请求在节点循环上完成的 future。"""
        if not self._alive():
            raise RuntimeError("vLLM engine is not running")
        node_loop = asyncio.get_running_loop()
        futures = {item.request_id: node_loop.create_future() for item in inputs}
        handoffs = [(item, asyncio.run_coroutine_threadsafe(
            self._add(item, futures[item.request_id], node_loop), self._loop)) for item in inputs]
        for item, handoff in handoffs:
            try:
                # 引擎线程若在接纳途中卡死或退出，不让节点循环无限等待。
                await asyncio.wait_for(asyncio.wrap_future(handoff), _SUBMIT_TIMEOUT_S)
            except Exception as exc:  # 引擎拒绝接纳：只让这一条失败
                self._settle(futures[item.request_id], exc, None)
        return futures

    def abort(self, request_id) -> bool:
        """对已提交的请求向引擎发出中止请求；引擎已不在运行则如实返回 False。"""
        if not self._alive():
            return False
        asyncio.run_coroutine_threadsafe(self._abort(request_id), self._loop)
        return True

    async def _abort(self, request_id: str) -> None:
        if request_id not in self._pending:
            return
        self._aborted.add(request_id)
        if self._pending[request_id] is not None:
            await self._send_abort(request_id)

    async def _send_abort(self, request_id: str) -> None:
        try:
            await self._engine.abort(request_id)
        except Exception:
            logger.exception("vLLM did not accept the abort for request %s", request_id)

    def drain_engine_events(self) -> list[tuple[str, dict]]:
        """读出上一次调用之后新增的引擎选中记录（节点事件循环线程调用）。"""
        if self._trace_path is None:
            return []
        # 引擎在送出结果之前写入 trace。读完已有记录后即可清理已结束的映射。
        with self._trace_lock:
            events, self._trace_offset = read_trace(self._trace_path, self._trace_offset)
            for event in events:
                for item in event["admitted"]:
                    internal_id = item["request_id"]
                    if internal_id in self._trace_ids:
                        item["engine_request_id"] = internal_id
                        item["request_id"] = self._trace_ids[internal_id]
                if event["resumed"]:
                    event["resumed_engine_request_ids"] = event["resumed"]
                    event["resumed"] = [self._trace_ids.get(rid, rid) for rid in event["resumed"]]
            for rid in self._finished_trace_ids:
                self._trace_ids.pop(rid, None)
            self._finished_trace_ids.clear()
        drained = []
        for event in events:
            self._selections.append(event)
            fields = {
                "request_ids": [item["request_id"] for item in event["admitted"]],
                "admitted": event["admitted"], "resumed": event["resumed"],
                "seq": event["seq"], "scheduler": event["scheduler"],
                "decision": event["decision"]}
            if "resumed_engine_request_ids" in event:
                fields["resumed_engine_request_ids"] = event["resumed_engine_request_ids"]
            drained.append(("engine_selected", fields))
        return drained

    def engine_selection(self, limit: int | None = None) -> list[dict]:
        """引擎每个调度步实际选中的请求（供验收取证与 /v1/status 查看）。"""
        selection = list(self._selections)
        return selection if limit is None else selection[-limit:]

    def close(self) -> None:
        loop, thread = self._loop, self._thread
        if loop is None or not thread.is_alive():
            return
        if self._engine is not None:
            try:
                asyncio.run_coroutine_threadsafe(self._shutdown(), loop).result(
                    timeout=_CLOSE_TIMEOUT_S)
            except (TimeoutError, RuntimeError):
                pass  # 引擎核心不响应时不再等待：下面直接停循环、收线程
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=_CLOSE_TIMEOUT_S)
        if self._trace_path is not None:
            os.environ.pop(TRACE_ENV, None)
