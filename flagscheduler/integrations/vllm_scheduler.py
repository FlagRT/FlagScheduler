"""vLLM 引擎内部调度器扩展（版本锁定）。

FlagScheduler 通过 ``scheduler_cls`` 把这里的类加载进 vLLM 的引擎核心进程，改变
的是引擎**每个调度步**的决定，而不是在外层转发请求。

改动的唯一一项决策：等待队列里"下一个被选中的请求"。原生取队头（FCFS 按到达
序）；``FlagScheduler`` 在同一优先级的等待候选中优先取剩余 prefill token 最少者
（见 candidate_queue）。token 预算、KV cache 管理、max_num_seqs、抢占与 chunked
prefill 仍由原生 ``Scheduler.schedule()`` 对被选中的请求照常执行。

类：
  FlagScheduler / FlagAsyncScheduler                 自定义决策（同步 / 异步调度模式）
  FlagNativeScheduler / FlagNativeAsyncScheduler     原生决策 + 同一份选中记录，作对照

每个调度步把**引擎实际选中**的请求 ID 与顺序写入选中记录（环境变量
``FLAGSCHEDULER_SCHEDULER_TRACE``，见 scheduler_trace）。插件加载成功、外层队列
顺序变化、响应顺序不同，都不能单独证明调度被接管；这份记录才是直接证据。

版本：0.20.2、0.21.0、0.24.0。其他版本、或版本号相同但接缝
结构不符的构建，导入即显式报错，不静默回退。
"""
from __future__ import annotations

from .candidate_queue import CHOOSERS, NATIVE_POLICY_NAME, POLICY_NAME, CandidateQueue
from .scheduler_trace import SchedulerTrace
from .versions import check_version
from .vllm_seam import check_waiting_queue

VLLM_VERSION = check_version()

from vllm.v1.core.sched.async_scheduler import AsyncScheduler  # noqa: E402
from vllm.v1.core.sched.request_queue import SchedulingPolicy  # noqa: E402
from vllm.v1.core.sched.scheduler import Scheduler  # noqa: E402


_SEAM_MISMATCH = check_waiting_queue(Scheduler)
if _SEAM_MISMATCH:
    raise RuntimeError(
        f"FlagScheduler engine scheduler: the installed vLLM {VLLM_VERSION} scheduler does not "
        "match the verified waiting-queue seam: " + "; ".join(_SEAM_MISMATCH)
        + ". It never falls back to native scheduling silently.")


class _CandidateOrder:
    """把原生等待队列包成 CandidateQueue，并记录每个调度步实际选中的请求。"""

    decision = POLICY_NAME

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.waiting = CandidateQueue(
            self.waiting, by_priority=self.policy == SchedulingPolicy.PRIORITY,
            chooser=CHOOSERS[self.decision])
        self.fs_trace = SchedulerTrace.from_env(scheduler=type(self).__name__,
                                                decision=self.decision)
        self.fs_trace.open()

    def schedule(self, *args, **kwargs):
        # EngineCore passes throttle_prefills from vLLM 0.24 onward.
        waiting_before = len(self.waiting) + len(self.skipped_waiting)
        output = super().schedule(*args, **kwargs)
        self.fs_trace.record(output, waiting_before=waiting_before,
                             running_after=len(self.running),
                             token_budget=self.max_num_scheduled_tokens)
        return output

    def shutdown(self) -> None:
        self.fs_trace.close()
        super().shutdown()


class _NativeOrder(_CandidateOrder):
    """对照模式：决策与原生相同（始终取队头），只多一份选中记录。"""

    decision = NATIVE_POLICY_NAME


class FlagScheduler(_CandidateOrder, Scheduler):
    """自定义决策，同步调度模式（vLLM 默认 ``--no-async-scheduling``）。"""


class FlagAsyncScheduler(_CandidateOrder, AsyncScheduler):
    """自定义决策，异步调度模式（``async_scheduling=True`` 时显式选择）。"""


class FlagNativeScheduler(_NativeOrder, Scheduler):
    """原生决策 + 选中记录，同步调度模式；用于同一组候选上的原生/自定义对照。"""


class FlagNativeAsyncScheduler(_NativeOrder, AsyncScheduler):
    """原生决策 + 选中记录，异步调度模式。"""


__all__ = ["FlagScheduler", "FlagAsyncScheduler", "FlagNativeScheduler",
           "FlagNativeAsyncScheduler", "VLLM_VERSION", "check_version", "seam_report"]


def seam_report() -> list[str]:
    """给诊断/测试用的接缝核对结果（空列表 = 一致）。"""
    return list(_SEAM_MISMATCH)
