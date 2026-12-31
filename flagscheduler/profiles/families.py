"""模型族策略模板：按计量单位给出 binding 配置草稿（纯数据 + 纯函数）。

模板值是"可跑通的保守起点"，不是调优结论；桶界/预算需按代表模型的
实测分布修订后形成独立 policy_version。真实后端可用性另见仓库 README：
torch-predict 的 zoo 当前只覆盖 DeepFM/DIN/MMoE 三个契约。
"""
from __future__ import annotations

from sched_engine.models.registry import all_profiles, get_profile

# 按计量单位的默认策略（对齐 examples 的演示量级）。
_METRIC_TEMPLATES: dict[str, dict] = {
    "token_length": {
        "policy_version": "family-token-v1",
        "bucket_upper_bounds": [64, 256, 1024, 2048],
        "max_batch_size": 8,
        "max_total_tokens": 8192,
        "max_wait_ms": 5.0,
        "max_padding_ratio": 0.5,
    },
    "sequence_length": {
        "policy_version": "family-seq-v1",
        "bucket_upper_bounds": [16, 64, 256],
        "max_batch_size": 8,
        "max_total_tokens": 1024,
        "max_wait_ms": 5.0,
        "max_padding_ratio": 0.5,
    },
    "nnz": {
        "policy_version": "family-nnz-v1",
        "bucket_upper_bounds": [8, 32, 128],
        "max_batch_size": 8,
        "max_total_tokens": 512,
        "max_wait_ms": 5.0,
    },
    "sample_count": {
        "policy_version": "family-sample-v1",
        "bucket_upper_bounds": [2, 4, 16],
        "max_batch_size": 8,
        "max_total_tokens": 64,
        "max_wait_ms": 5.0,
    },
}

# 按任务的后端建议；"mock" 表示该任务暂无真实执行适配器（协议链路可用）。
_TASK_BACKENDS: dict[str, str] = {
    "embed": "vllm-embed",
    "rerank": "mock",
    "predict": "torch-predict",
}

# torch-predict zoo 已实现的 predict 契约；其余 predict 契约需要 python: 工厂。
_TORCH_ZOO_CONTRACTS = {"DeepFM", "DIN", "MMoE"}


def policy_template(model_id: str, *, binding_id: str | None = None) -> dict:
    """模型契约 -> 可被 parse_config 直接接受的 binding 草稿（不含额外字段）。"""
    profile = get_profile(model_id)
    if profile is None:
        known = sorted({p.model_id for p in all_profiles()})
        raise ValueError(f"unknown model contract {model_id!r}; available: {known}")
    backend = _TASK_BACKENDS.get(profile.task, "mock")
    if backend == "torch-predict" and profile.model_id not in _TORCH_ZOO_CONTRACTS:
        backend = "mock"
    template = dict(_METRIC_TEMPLATES[profile.cost_metric])
    return {
        "id": binding_id or profile.model_id.lower().replace(" ", "-").replace("&", "and"),
        "model": profile.model_id,
        "backend": backend,
        "policy": template,
    }


def explain(model_id: str) -> str:
    """模板口径说明（CLI 附注，不进配置）。"""
    profile = get_profile(model_id)
    if profile is None:
        raise ValueError(f"unknown model contract {model_id!r}")
    parts = [f"family={profile.family} metric={profile.cost_metric} task={profile.task}"]
    if profile.model_id not in _TORCH_ZOO_CONTRACTS and profile.task == "predict":
        parts.append("torch-predict zoo 暂未实现该契约，先用 mock 打通调度链路；"
                     "真实权重可用 python: 工厂接入")
    parts.append("模板是保守起点：桶界/预算需按实测分布修订并形成独立 policy_version")
    return "; ".join(parts)


def all_family_templates() -> dict[str, dict]:
    """每个计量单位一份模板副本（便于工具层枚举展示）。"""
    return {metric: dict(template) for metric, template in _METRIC_TEMPLATES.items()}
