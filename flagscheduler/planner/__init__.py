"""决策核命名空间：Planner 装配（工厂 + planner_options 透传）。

组批算法本体仍在 dynamic_batching（flagscheduler 与旧 sched_engine 命名
空间共享同一实现，不复制）。本模块只负责装配：默认 batch-coordinator、
插件装载与 planner_options 参数透传（v0.2.0 起支持）。
"""
from __future__ import annotations

from dynamic_batching import BatchCoordinator
from dynamic_batching.types import BatchPolicy

from ..backends import load_plugin

_COORDINATOR_OPTIONS = ("scan_window", "stats_maxlen", "strict_duplicate_detection")


def policies_from_config(config) -> list[BatchPolicy]:
    """binding 策略 -> BatchPolicy 列表（binding id 作为协调器的模型键）。"""
    return [
        BatchPolicy(
            model_id=b.id,
            **{**b.policy, "bucket_upper_bounds": tuple(b.policy["bucket_upper_bounds"])},
        )
        for b in config.bindings
    ]


def build_planner(config, *, clock):
    """按节点配置装配 Planner；工厂签名 factory(policies=..., clock=..., **options)。"""
    policies = policies_from_config(config)
    options = dict(getattr(config, "planner_options", {}) or {})
    if config.planner == "batch-coordinator":
        unknown = options.keys() - set(_COORDINATOR_OPTIONS)
        if unknown:
            raise ValueError(
                f"unknown batch-coordinator options: {sorted(unknown)}; "
                f"available: {sorted(_COORDINATOR_OPTIONS)}")
        options.setdefault("strict_duplicate_detection", False)
        options.setdefault("stats_maxlen", 256)
        return BatchCoordinator(policies=policies, clock=clock, **options)
    factory = load_plugin(config.planner, "flagscheduler.planners")
    return factory(policies=policies, clock=clock, **options)


__all__ = ["BatchCoordinator", "build_planner", "policies_from_config"]
