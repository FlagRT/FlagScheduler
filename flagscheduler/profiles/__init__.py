"""画像层：模型族策略模板与执行能力描述（纯数据，无调度决策）。

模板是策略库的种子：按计量单位给出可被 parse_config 直接接受的
binding 草稿，接入时按实测调参；500 模型规模化时的配置生成入口。
"""
from .capability import CapabilityReport, capability_matrix
from .families import all_family_templates, explain, policy_template

__all__ = ["CapabilityReport", "all_family_templates", "capability_matrix",
           "explain", "policy_template"]
