"""执行层：binding 级实例注册表（v0.2.0 每 binding 单实例）。

节点仍是"每 binding 同时至多一个在途批"的串行执行模型；本注册表收敛
实例状态（在途批数、执行耗时 EWMA），为多实例并发与按预计完成时间选择
实例（后续演进）提供缝隙，不引入任何并发行为。
"""
from .instances import InstanceHandle, InstanceRegistry

__all__ = ["InstanceHandle", "InstanceRegistry"]
