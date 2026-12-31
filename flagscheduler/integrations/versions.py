"""FlagScheduler 引擎调度器支持的 vLLM 版本表（不 import vLLM）。

CLI、catalog 与调度器模块共用同一张表：catalog 据此决定是否为当前安装登记
内置调度器脚本；调度器模块在被 vLLM 引擎核心进程导入时据此显式拒绝不支持的
版本。两处口径必须一致，所以放在同一个不带 vLLM 依赖的模块里。
"""
from __future__ import annotations

from importlib import metadata

# 每个版本都对照上游源码核对过等待队列接缝（见 vllm_seam.check_waiting_queue）：
#   0.20.2 —— 上游 bc150f50
#   0.21.0 —— 上游 tag v0.21.0
SUPPORTED_VERSIONS = ("0.20.2", "0.21.0", "0.24.0")

ENGINE_SCHEDULER_MODULE = "flagscheduler.integrations.vllm_scheduler"
# catalog 里的内置脚本 ID -> (同步类, 异步类)
BUILTIN_SCHEDULERS = {
    "flagscheduler": ("FlagScheduler", "FlagAsyncScheduler"),              # 自定义决策
    "flagscheduler-native": ("FlagNativeScheduler", "FlagNativeAsyncScheduler"),  # 原生决策 + 选中记录
}
RESERVED_SCRIPT_IDS = ("default", *BUILTIN_SCHEDULERS)


def installed_version() -> str:
    """当前解释器里 vLLM 的发行版版本串（可能带本地构建标签，如 '0.20.2+empty'）。"""
    try:
        return metadata.version("vllm")
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            "vLLM is not installed in this interpreter; FlagScheduler's engine scheduler "
            "is loaded inside a vLLM engine process") from exc


def public_version(version: str) -> str:
    """去掉本地构建标签：'0.20.2+empty' -> '0.20.2'。"""
    return version.split("+", 1)[0]


def check_version(version: str | None = None) -> str:
    """版本不在支持表内即显式报错；绝不静默退回原生调度。"""
    version = installed_version() if version is None else version
    if public_version(version) not in SUPPORTED_VERSIONS:
        raise RuntimeError(
            f"FlagScheduler engine scheduler targets vLLM {', '.join(SUPPORTED_VERSIONS)}; "
            f"found {version!r}. Use a version-specific scheduler plugin: it never falls "
            "back to native scheduling silently.")
    return version


def builtin_class(script_id: str, mode: str) -> str:
    """内置脚本 ID 与调度模式 -> 可被 ``scheduler_cls`` 解析的点分类名。"""
    sync, asynchronous = BUILTIN_SCHEDULERS[script_id]
    return f"{ENGINE_SCHEDULER_MODULE}.{asynchronous if mode == 'async' else sync}"
