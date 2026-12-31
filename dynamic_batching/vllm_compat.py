"""vLLM 版本兼容辅助。

池化/embedding 路径的选择方式随版本变化：

- vLLM 0.20.x：``EngineArgs`` 提供 ``runner="pooling"``；
- vLLM 0.21+：改用 ``task="embed"``，不再接受 ``runner``。

示例、基准与运行时统一从这里取选项，避免把版本号写死在调用点。判断依据是
``EngineArgs.__init__`` 的实际参数名，而不是猜测版本字符串。
"""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Container


def pooling_option_for(params: Container[str]) -> dict[str, str]:
    """按 ``EngineArgs`` 的参数集合返回池化模式选项。

    ``params`` 只用于判断键是否存在，便于在没有 vLLM 的测试环境里直接覆盖。
    """
    if "task" in params:
        return {"task": "embed"}
    if "runner" in params:
        return {"runner": "pooling"}
    raise RuntimeError(
        "this vLLM build exposes neither 'task' nor 'runner' in EngineArgs; "
        "cannot select the pooling/embedding path"
    )


def pooling_llm_options() -> dict[str, str]:
    """探测当前安装的 vLLM，返回可展开进 ``LLM(...)`` 的池化选项。"""
    from vllm.engine.arg_utils import EngineArgs

    return pooling_option_for(inspect.signature(EngineArgs.__init__).parameters)


def scoring_option_for(params: Container[str]) -> dict[str, str]:
    """``LLM.score`` / ``LLM.classify`` 的入口选项。

    score/classify 走同一套 pooling 流水线：0.20.x 用 ``runner="pooling"``，
    0.21+ 用 ``task="score"``（``LLM.score`` 在运行时还会校验
    ``runner_type == "pooling"``、``num_labels == 1``）。
    """
    if "task" in params:
        return {"task": "score"}
    if "runner" in params:
        return {"runner": "pooling"}
    raise RuntimeError(
        "this vLLM build exposes neither 'task' nor 'runner' in EngineArgs; "
        "cannot select the scoring/pooling path"
    )


def scoring_llm_options() -> dict[str, str]:
    """探测当前安装的 vLLM，返回可展开进 ``LLM(...)`` 的 score 选项。"""
    from vllm.engine.arg_utils import EngineArgs

    return scoring_option_for(inspect.signature(EngineArgs.__init__).parameters)


def llm_model_config(llm):
    """按 vLLM 版本取 ``LLM`` 的 ``ModelConfig``。

    0.20+ 直接暴露 ``llm.model_config``；旧版（如 0.11）位于
    ``llm.llm_engine.model_config``。都没有时返回 ``None``，由调用方
    决定回退行为。
    """
    cfg = getattr(llm, "model_config", None)
    if cfg is None:
        cfg = getattr(getattr(llm, "llm_engine", None), "model_config", None)
    return cfg


def load_metering_tokenizer(llm):
    """为成本计量加载独立 tokenizer 实例。

    ``LLM.embed`` 会在调用方进程内用 ``llm.get_tokenizer()`` 返回的 Rust
    tokenizer 分词；该对象不可重入。运行时在事件循环线程调用 ``count_cost``
    （计量），而 ``execute`` 在线程池里调用 ``embed``，两者若共用同一实例会抛
    ``RuntimeError: Already borrowed``。这里从同一模型目录再加载一个实例，
    只用于计量，因此不需要加锁，也不会阻塞事件循环。

    模型目录无法直接加载时（例如依赖 trust_remote_code 的自定义 tokenizer），
    退回 ``llm.get_tokenizer()`` 并给出警告；调用方需自行保证不跨线程并发使用。
    """
    model_path = getattr(llm_model_config(llm), "model", None)
    if model_path:
        try:
            from transformers import AutoTokenizer

            return AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
        except Exception as exc:  # noqa: BLE001 - fallback must not mask embed path
            warnings.warn(
                f"cannot load a dedicated metering tokenizer from {model_path!r}: {exc}; "
                "falling back to llm.get_tokenizer(), which must not be used concurrently "
                "with LLM.embed",
                RuntimeWarning,
                stacklevel=2,
            )
    return llm.get_tokenizer()
