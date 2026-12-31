"""Execution plugins. Model payloads and output shapes stay in this layer."""
from __future__ import annotations

import hashlib
from importlib.metadata import entry_points
import json

from sched_engine.models.registry import get_profile
from flagscheduler.deployment import load_symbol
from .contracts import ExecutionOutput, positive_int


class MockBackend:
    """Deterministic protocol fixture, never presented as actual inference."""
    def __init__(self, binding):
        self.profile = get_profile(binding.model)

    def count_cost(self, payload):
        if self.profile.cost_metric == "token_length":
            if not isinstance(payload, str) or not payload.strip():
                raise ValueError("mock text input must be nonempty text")
            return len(payload.split())  # Mock only; never used for real models.
        if not isinstance(payload, dict):
            raise ValueError("mock structured input must be an object")
        return positive_int(payload.get(self.profile.cost_metric), self.profile.cost_metric)

    def execute(self, inputs):
        outputs = []
        for item in inputs:
            digest = hashlib.sha256(json.dumps(item.payload, sort_keys=True).encode()).digest()
            scores = [int.from_bytes(digest[i:i + 4], "big") / (2**32 - 1) for i in range(0, 32, 4)]
            value = scores if self.profile.task == "embed" else (
                {"ctr": scores[0], "cvr": scores[1]} if self.profile.output_kind == "multi-head" else scores[0])
            outputs.append(ExecutionOutput(item.request_id, {"mock": True, "output": value}))
        return outputs

    def close(self):
        pass


class VllmEmbeddingBackend:
    """Lazy in-process LLM.embed path; must run in a vLLM-capable Python.

    This controls outer batches. Internal scheduler selection comes from the
    saved environment catalog, or an explicit version-pinned llm_options entry.
    """
    def __init__(self, binding):
        from .vllm_engine import apply_plugin_environment, resolve_scheduler
        options = dict(binding.options)
        unknown = options.keys() - {"model_path", "llm_options", "expect_version", "scheduler_state_dir"}
        if unknown:
            raise ValueError(f"unknown vllm-embed options: {sorted(unknown)}")
        model_path = options.get("model_path")
        if not isinstance(model_path, str) or not model_path:
            raise ValueError("vllm-embed requires explicit model_path")
        mode = "async" if options.get("llm_options", {}).get("async_scheduling") else "sync"
        choice, llm_options = resolve_scheduler(options, mode=mode)
        llm_options["async_scheduling"] = mode == "async"
        apply_plugin_environment(choice)
        self.scheduler_info = {**choice, "current": True,
                               "labels": (["Default"] if choice["default"] else []) + ["Currently"],
                               "mode": mode, "selection_scope": "binding configuration at startup"}
        from vllm import LLM
        from dynamic_batching.vllm_embed_adapter import VllmEmbedExecutor
        from dynamic_batching.vllm_compat import load_metering_tokenizer
        self.llm = LLM(model=model_path, **llm_options)
        self.executor = VllmEmbedExecutor(self.llm)
        # count_cost() runs on the event-loop thread while execute() runs in a
        # worker thread; LLM.embed tokenizes with llm.get_tokenizer(), whose Rust
        # tokenizer is not re-entrant. A dedicated metering instance avoids the
        # RuntimeError("Already borrowed") race without blocking the loop.
        self.tokenizer = load_metering_tokenizer(self.llm)

    def count_cost(self, payload):
        if not isinstance(payload, str) or not payload.strip():
            raise ValueError("embedding payload must be nonempty text")
        count = len(self.tokenizer.encode(payload))
        if count > self.executor.max_length:
            raise ValueError("input exceeds model length; no implicit truncation")
        return count

    def execute(self, inputs):
        vectors = self.executor.embed([item.payload for item in inputs])
        if len(vectors) != len(inputs):
            raise ValueError("vLLM returned a different number of outputs")
        return [ExecutionOutput(item.request_id, vector.tolist())
                for item, vector in zip(inputs, vectors)]

    def close(self):
        # vLLM owns worker teardown at process exit. Do not kill global workers.
        pass


def load_plugin(name: str, group: str):
    if name.startswith("python:"):
        return load_symbol(name[len("python:"):])
    found = list(entry_points(group=group, name=name))
    if len(found) != 1:
        raise ValueError(f"expected exactly one {group} entry point named {name!r}")
    return found[0].load()


def _torch_predict_factory(binding):
    # torch 只在真正选中该后端时才加载，控制面保持纯标准库。
    from .torch_predict import TorchPredictBackend
    return TorchPredictBackend(binding)


def _vllm_engine_factory(binding):
    # vLLM 只在真正选中该后端时才加载（在引擎线程里），控制面保持纯标准库。
    from .vllm_engine import VllmEngineBackend
    return VllmEngineBackend(binding)


def create_backend(binding):
    builtins = {"mock": MockBackend, "vllm-embed": VllmEmbeddingBackend,
                "torch-predict": _torch_predict_factory,
                "vllm-engine": _vllm_engine_factory}
    factory = builtins.get(binding.backend)
    if factory is None:
        factory = load_plugin(binding.backend, "flagscheduler.backends")
    backend = factory(binding)
    # 引擎型后端以 submit + max_inflight 代替 execute（逐请求候选，见 contracts.Backend）。
    execution = ("submit",) if callable(getattr(backend, "submit", None)) else ("execute",)
    for method in ("count_cost", *execution, "close"):
        if not callable(getattr(backend, method, None)):
            raise ValueError(f"backend missing {method}")
    return backend
