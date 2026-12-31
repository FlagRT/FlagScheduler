"""测试夹具：在不依赖 vLLM 的进程里替换 VllmEngineBackend 所依赖的 vLLM 对象。

提供假的 RequestOutputCollector、池化参数类型、记录型引擎，以及 catalog / 版本打桩。
引擎对象本身由各测试提供（``create_engine`` 的替换实现），因此同一套后端链路既可以
对接"记录型"假引擎（后端单测），也可以对接"会做选择"的假引擎（A/B 脚本单测）。
"""
import asyncio
import sys
import threading
from types import SimpleNamespace
from uuid import uuid4

from flagscheduler import vllm_engine
from flagscheduler.discovery import inspect_vllm

VERSION = "0.21.0"


class Tensor:
    def __init__(self, data):
        self.data = list(data)

    def detach(self):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return list(self.data)


class Collector:
    """vLLM RequestOutputCollector 的最小同构实现。"""

    def __init__(self, request_id):
        self.request_id = f"{request_id}-{uuid4().hex[:8]}"
        self.output = None
        self.ready = asyncio.Event()

    def put(self, output):
        self.output = output
        self.ready.set()

    async def get(self):
        while self.output is None:
            await self.ready.wait()
        output, self.output = self.output, None
        self.ready.clear()
        return output


def finished(vector):
    """一条已完成的池化输出（与真实 PoolingRequestOutput 同构的最小对象）。"""
    return SimpleNamespace(finished=True, outputs=SimpleNamespace(data=Tensor(vector)))


class FakePoolingParams:
    def __init__(self, *, task):
        self.task = task


class RecordingEngine:
    """记录每次 vLLM 调用发生在哪个线程；结果由测试显式投递到引擎循环。

    真实 vLLM 在引擎循环线程上 ``collector.put()``；这里的结果投递同样必须经引擎
    循环，否则另一个事件循环上的等待者不会被唤醒。
    """

    model_config = SimpleNamespace(max_model_len=12)

    def __init__(self):
        self.collectors = {}
        self.added = []
        self.aborted = []
        self.reject = set()
        self.threads = set()
        self.shutdown_called = False
        self.loop = None

    async def add_request(self, request_id, prompt, params, priority=0):
        self.loop = asyncio.get_running_loop()
        self.threads.add(threading.get_ident())
        if request_id in self.reject:
            raise ValueError(f"{request_id}: input exceeds model length")
        self.added.append({"request_id": request_id, "prompt": prompt,
                           "priority": priority, "task": params.task})
        self.collectors[request_id] = Collector(request_id)
        return self.collectors[request_id]

    async def abort(self, request_id):
        self.threads.add(threading.get_ident())
        for rid in [request_id] if isinstance(request_id, str) else request_id:
            self.aborted.append(rid)
            if rid in self.collectors:
                self.collectors[rid].put(finished([]))  # 中止的池化请求：空张量

    def shutdown(self):
        self.shutdown_called = True

    def finish(self, request_id, vector):
        """测试线程调用：把结果投递到引擎循环上，等它写入 collector。"""
        on_loop(self.loop, self._emit(request_id, vector))

    async def _emit(self, request_id, vector):
        self.collectors[request_id].put(finished(vector))


def on_loop(loop, coroutine, timeout=5):
    """把协程排到引擎循环上执行并等待完成。"""
    return asyncio.run_coroutine_threadsafe(coroutine, loop).result(timeout)


def install(monkeypatch, tmp_path, create_engine):
    """替换 VllmEngineBackend 依赖的全部 vLLM 触点；返回每次建引擎时收到的参数。"""
    for name in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "XDG_CACHE_HOME", "TMPDIR"):
        monkeypatch.setenv(name, str(tmp_path / "cache" / name.lower()))
    monkeypatch.setenv("FLAGSCHEDULER_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr("importlib.metadata.version", lambda name: VERSION)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(PoolingParams=FakePoolingParams))
    monkeypatch.setattr(vllm_engine, "load_metering_tokenizer",
                        lambda engine: SimpleNamespace(encode=lambda text: text.split()))
    package = tmp_path / "vllm"
    for relative in ("config/scheduler.py", "v1/core/sched/scheduler.py",
                     "v1/core/sched/async_scheduler.py", "v1/core/sched/interface.py"):
        (package / relative).parent.mkdir(parents=True, exist_ok=True)
        (package / relative).write_text("# fixture\n")
    install_info = {"framework": "vllm", "python": "/env/bin/python", "version": VERSION,
                    "package_path": str(package), "scheduler": inspect_vllm(package)}
    from flagscheduler.catalog import SchedulerCatalog
    monkeypatch.setattr("flagscheduler.catalog.SchedulerCatalog",
                        lambda python, *, mode, state_dir=None: SchedulerCatalog(
                            python, installation=install_info, state_dir=tmp_path / "state", mode=mode))
    calls = []

    def factory(model_path, llm_options):
        made = create_engine(model_path, dict(llm_options))
        calls.append({"model_path": model_path, "llm_options": dict(llm_options), "engine": made})
        return made

    monkeypatch.setattr(vllm_engine, "create_engine", factory)
    return calls
