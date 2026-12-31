"""Strict, versioned JSON configuration; no framework imports."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

from sched_engine.models.registry import get_profile
from .contracts import positive_int, finite_number


@dataclass(frozen=True)
class BindingConfig:
    id: str
    model: str
    backend: str
    options: dict
    policy: dict
    model_version: str = "default"
    # 对外服务声明（可选）：{"name": V2 模型名, "codec": 输入输出适配, "priority"?, "slo_ms"?}
    served: dict | None = None


@dataclass(frozen=True)
class NodeConfig:
    bindings: tuple[BindingConfig, ...]
    max_pending: int = 1024
    result_history: int = 1024
    planner: str = "batch-coordinator"
    planner_options: dict = field(default_factory=dict)
    event_log: str | None = None
    schema_version: int = 1


def _keys(value: dict, allowed: set, context: str):
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be an object")
    if value.keys() - allowed:
        raise ValueError(f"unknown {context} fields: {sorted(value.keys() - allowed)}")


def _parse_served(value, binding_id: str) -> dict:
    """binding 的对外服务声明：调用方只用模型名选服务，设备/后端/调度器由 binding 决定。"""
    _keys(value, {"name", "codec", "priority", "slo_ms"}, "served")
    name, codec = value.get("name"), value.get("codec")
    for label, text in (("name", name), ("codec", codec)):
        if not isinstance(text, str) or not text:
            raise ValueError(f"served {label} must be a nonempty string")
    if "/" in name or " " in name:
        raise ValueError("served name cannot contain '/' or whitespace (it is a URL path segment)")
    priority = value.get("priority", 0)
    if isinstance(priority, bool) or not isinstance(priority, int):
        raise ValueError("served priority must be an integer")
    slo_ms = value.get("slo_ms")
    if slo_ms is not None:
        finite_number(slo_ms, "served slo_ms")
    return {"name": name, "codec": codec, "priority": priority, "slo_ms": slo_ms}


def parse_config(data: dict) -> NodeConfig:
    _keys(data, {"schema_version", "bindings", "max_pending", "result_history",
                 "planner", "planner_options", "event_log"}, "config")
    if type(data.get("schema_version")) is not int or data["schema_version"] != 1:
        raise ValueError("schema_version must be 1")
    bindings = data.get("bindings")
    if not isinstance(bindings, list) or not bindings:
        raise ValueError("bindings must be a nonempty array")
    parsed = []
    ids = set()
    served_names = set()
    from dynamic_batching.types import BatchPolicy
    for binding in bindings:
        _keys(binding, {"id", "model", "backend", "options", "policy", "model_version", "served"}, "binding")
        if not {"id", "model", "backend", "policy"} <= binding.keys():
            raise ValueError("binding requires id, model, backend, policy")
        for field in ("id", "model", "backend", "model_version"):
            if not isinstance(binding.get(field, "default"), str) or not binding.get(field, "default"):
                raise ValueError(f"binding {field} must be a nonempty string")
        if "|" in binding["id"] or "|" in binding.get("model_version", ""):
            raise ValueError("binding id/model_version cannot contain compatibility separator '|'")
        if binding["id"] in ids:
            raise ValueError("duplicate binding id")
        ids.add(binding["id"])
        profile = get_profile(binding["model"])
        if profile is None:
            raise ValueError(f"unknown model contract: {binding['model']}")
        options = binding.get("options", {})
        if not isinstance(options, dict):
            raise ValueError("backend options must be an object")
        if binding["backend"] == "vllm-embed" and profile.task != "embed":
            raise ValueError("vllm-embed only implements embedding; reranking requires a task adapter")
        if binding["backend"] == "vllm-engine" and profile.task != "embed":
            raise ValueError("vllm-engine only implements embedding in this slice")
        if binding["backend"] == "torch-predict" and profile.task != "predict":
            raise ValueError("torch-predict only implements predict-task contracts")
        if "served" in binding:
            served = _parse_served(binding["served"], binding["id"])
            if served["name"] in served_names:
                raise ValueError(f"duplicate served model name: {served['name']}")
            served_names.add(served["name"])
        else:
            served = None
        if not isinstance(binding["policy"], dict):
            raise ValueError("policy must be an object")
        policy = dict(binding["policy"])
        _keys(policy, {"policy_version", "bucket_upper_bounds", "max_batch_size", "max_total_tokens",
                       "max_wait_ms", "allow_adjacent_bucket_merge", "max_padding_ratio",
                       "aging_slope_ms", "aging_max_boost"}, "policy")
        for key in ("max_batch_size", "max_total_tokens"):
            positive_int(policy.get(key), key)
        finite_number(policy.get("max_wait_ms"), "max_wait_ms")
        if "allow_adjacent_bucket_merge" in policy and not isinstance(policy["allow_adjacent_bucket_merge"], bool):
            raise ValueError("allow_adjacent_bucket_merge must be boolean")
        if policy.get("max_padding_ratio") is not None:
            ratio = finite_number(policy["max_padding_ratio"], "max_padding_ratio")
            if ratio >= 1:
                raise ValueError("max_padding_ratio must be < 1")
        bounds = policy.get("bucket_upper_bounds")
        if not isinstance(bounds, list) or not bounds:
            raise ValueError("bucket_upper_bounds must be a nonempty array")
        if policy.get("aging_slope_ms") is not None:
            finite_number(policy["aging_slope_ms"], "aging_slope_ms", minimum=0)
            if policy["aging_slope_ms"] <= 0:
                raise ValueError("aging_slope_ms must be > 0 when set")
        if policy.get("aging_max_boost", 0):
            if not isinstance(policy.get("aging_max_boost"), int) or isinstance(policy.get("aging_max_boost"), bool):
                raise ValueError("aging_max_boost must be a nonnegative integer")
            if policy.get("aging_slope_ms") is None:
                raise ValueError("aging_max_boost requires aging_slope_ms")
        # Use binding ID as the coordinator's model key: two models, model
        # revisions or execution configurations can never share a policy lane.
        BatchPolicy(model_id=binding["id"], **{**policy, "bucket_upper_bounds": tuple(bounds)})
        parsed.append(BindingConfig(**{**binding, "options": options, "policy": policy, "served": served}))
    planner = data.get("planner", "batch-coordinator")
    if not isinstance(planner, str) or not planner:
        raise ValueError("planner must name a plugin")
    planner_options = data.get("planner_options", {})
    if not isinstance(planner_options, dict):
        raise ValueError("planner_options must be an object")
    event_log = data.get("event_log")
    if event_log is not None and (not isinstance(event_log, str) or not event_log):
        raise ValueError("event_log must be a nonempty path string or absent")
    return NodeConfig(tuple(parsed), positive_int(data.get("max_pending", 1024), "max_pending"),
                      positive_int(data.get("result_history", 1024), "result_history"), planner,
                      dict(planner_options), event_log)


def load_config(path: str) -> NodeConfig:
    return parse_config(json.loads(Path(path).read_text(encoding="utf-8")))
