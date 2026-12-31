"""torch-predict 后端的无 torch 输入契约：payload 校验与同源计量。

本模块保持纯标准库：配置错误（未知 zoo、schema 不符、特征越界）在加载
torch 之前即可暴露，count_cost 因此不初始化模型、不做 I/O。引擎执行时用
同一组函数二次核对，不一致令整批失败，不给隐式修正。
"""
from __future__ import annotations

import math

# 内置 zoo：架构级参考实现（随机初始化）。zoo 名与模型契约一一对应，
# 不允许拿 DeepFM 架构冒充其他契约运行。
ZOO_MODELS = {"deepfm": "DeepFM", "din": "DIN", "mmoe": "MMoE"}

_NNZ_KEYS = {"nnz", "indices", "values", "dense"}
_SEQUENCE_KEYS = {"sequence_length", "target_item", "target_cate", "item_ids", "cate_ids"}
_SAMPLE_KEYS = {"sample_count", "features"}


def _positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _nonneg_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _finite(value, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must contain finite numbers only")


def _keys(payload, allowed: set, context: str) -> None:
    if not isinstance(payload, dict):
        raise ValueError(f"{context} payload must be an object")
    unknown = payload.keys() - allowed
    if unknown:
        raise ValueError(f"unknown {context} payload fields: {sorted(unknown)}")


def _id_list(values, length: int, bound: int | None, name: str) -> None:
    if not isinstance(values, list) or len(values) != length:
        raise ValueError(f"{name} must be a list of length {length}")
    for item in values:
        item = _nonneg_int(item, name)
        if bound is not None and item >= bound:
            raise ValueError(f"{name} entry {item} exceeds bound {bound - 1}")


def resolve_model_spec(options: dict) -> tuple[str, str]:
    """返回 ("zoo", name) 或 ("python", symbol)；zoo 与 model 互斥且必居其一。"""
    has_zoo, has_model = "zoo" in options, "model" in options
    if has_zoo == has_model:
        raise ValueError("torch-predict options require exactly one of 'zoo' or 'model'")
    if has_zoo:
        zoo = options["zoo"]
        if not isinstance(zoo, str) or zoo not in ZOO_MODELS:
            raise ValueError(f"unknown zoo model {zoo!r}; available: {sorted(ZOO_MODELS)}")
        return "zoo", zoo
    symbol = options["model"]
    if not isinstance(symbol, str) or not symbol.startswith("python:"):
        raise ValueError("torch-predict model must be a 'python:module.symbol' factory")
    return "python", symbol[len("python:"):]


def validate_zoo_contract(zoo: str, model_id: str) -> None:
    expected = ZOO_MODELS[zoo]
    if model_id != expected:
        raise ValueError(f"zoo {zoo!r} implements contract {expected!r}; binding declares {model_id!r}")


def _dim_positive_int(dims: dict, key: str, *, default=None) -> int:
    value = dims.get(key, default)
    if value is None:
        raise ValueError(f"dims.{key} is required")
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"dims.{key} must be a positive integer")
    return value


def _dim_layers(dims: dict) -> list[int]:
    layers = dims.get("dnn")
    if not isinstance(layers, list) or not layers:
        raise ValueError("dims.dnn must be a nonempty array of positive integers")
    for width in layers:
        if isinstance(width, bool) or not isinstance(width, int) or width < 1:
            raise ValueError("dims.dnn must be a nonempty array of positive integers")
    return list(layers)


def validate_dims(zoo: str, dims: dict) -> None:
    """zoo 模型的维度声明校验；python: 自定义工厂不经过本函数。"""
    if not isinstance(dims, dict):
        raise ValueError("dims must be an object")
    unknown = dims.keys() - _ZOO_DIM_KEYS[zoo]
    if unknown:
        raise ValueError(f"unknown dims fields for {zoo}: {sorted(unknown)}")
    if zoo == "deepfm":
        dense = dims.get("dense_dim", 0)
        if isinstance(dense, bool) or not isinstance(dense, int) or dense < 0:
            raise ValueError("dims.dense_dim must be a nonnegative integer")
        _dim_positive_int(dims, "fields")
        _dim_positive_int(dims, "vocab")
        _dim_positive_int(dims, "embed_dim")
        _dim_layers(dims)
    elif zoo == "din":
        _dim_positive_int(dims, "item_vocab")
        _dim_positive_int(dims, "cate_vocab")
        _dim_positive_int(dims, "embed_dim")
        _dim_layers(dims)
    else:  # mmoe
        tasks = dims.get("tasks")
        if (not isinstance(tasks, list) or len(tasks) < 2
                or any(not isinstance(t, str) or not t for t in tasks)):
            raise ValueError("dims.tasks must be an array of at least two head names")
        _dim_positive_int(dims, "feature_dim")
        _dim_positive_int(dims, "experts")
        _dim_positive_int(dims, "expert_dim")
        _dim_positive_int(dims, "tower_dim")


_ZOO_DIM_KEYS = {
    "deepfm": {"fields", "vocab", "embed_dim", "dnn", "dense_dim"},
    "din": {"item_vocab", "cate_vocab", "embed_dim", "dnn"},
    "mmoe": {"feature_dim", "experts", "expert_dim", "tasks", "tower_dim"},
}


def zoo_limits(zoo: str, dims: dict) -> dict:
    """从 dims 推导各计量口径的特征边界；执行前用于逐请求校验。"""
    if zoo == "deepfm":
        return {"max_field": dims["fields"], "max_id": dims["vocab"], "dense_dim": dims.get("dense_dim", 0)}
    if zoo == "din":
        return {"max_item": dims["item_vocab"], "max_cate": dims["cate_vocab"]}
    return {"feature_dim": dims["feature_dim"]}


def count_nnz(payload, limits: dict) -> int:
    """nnz 族：声明值必须等于 indices/values 实际长度（同源计量）。"""
    _keys(payload, _NNZ_KEYS, "nnz")
    nnz = _positive_int(payload.get("nnz"), "nnz")
    indices, values = payload.get("indices"), payload.get("values")
    if not isinstance(indices, list) or not isinstance(values, list):
        raise ValueError("indices/values must be lists")
    if len(indices) != nnz or len(values) != nnz:
        raise ValueError(f"indices/values length must equal nnz={nnz}")
    for pair in indices:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("indices entries must be [field, id] pairs")
        field = _nonneg_int(pair[0], "indices field")
        _nonneg_int(pair[1], "indices id")
        if limits.get("max_field") is not None and field >= limits["max_field"]:
            raise ValueError(f"indices field {field} exceeds bound {limits['max_field'] - 1}")
        if limits.get("max_id") is not None and pair[1] >= limits["max_id"]:
            raise ValueError(f"indices id {pair[1]} exceeds bound {limits['max_id'] - 1}")
    for value in values:
        _finite(value, "values")
    dense = payload.get("dense")
    dense_dim = limits.get("dense_dim", 0)
    if dense is None and dense_dim:
        raise ValueError(f"dense features are required when dense_dim={dense_dim}")
    if dense is not None:
        if not dense_dim:
            raise ValueError("dense features provided but dense_dim is 0")
        if not isinstance(dense, list) or len(dense) != dense_dim:
            raise ValueError(f"dense must be a list of length dense_dim={dense_dim}")
        for value in dense:
            _finite(value, "dense")
    return nnz


def count_sequence(payload, limits: dict) -> int:
    """sequence_length 族：声明值必须等于行为序列实际长度。"""
    _keys(payload, _SEQUENCE_KEYS, "sequence")
    length = _positive_int(payload.get("sequence_length"), "sequence_length")
    _id_list(payload.get("item_ids"), length, limits.get("max_item"), "item_ids")
    _id_list(payload.get("cate_ids"), length, limits.get("max_cate"), "cate_ids")
    target = _nonneg_int(payload.get("target_item"), "target_item")
    if limits.get("max_item") is not None and target >= limits["max_item"]:
        raise ValueError(f"target_item {target} exceeds bound {limits['max_item'] - 1}")
    target_cate = _nonneg_int(payload.get("target_cate"), "target_cate")
    if limits.get("max_cate") is not None and target_cate >= limits["max_cate"]:
        raise ValueError(f"target_cate {target_cate} exceeds bound {limits['max_cate'] - 1}")
    return length


def count_samples(payload, limits: dict) -> int:
    """sample_count 族：一个请求可打包 N 个样本，features 为 N×dim 展平。"""
    _keys(payload, _SAMPLE_KEYS, "sample_count")
    count = _positive_int(payload.get("sample_count"), "sample_count")
    feature_dim = limits.get("feature_dim")
    if feature_dim is None:
        raise ValueError("feature_dim limit is required for sample_count payloads")
    features = payload.get("features")
    if not isinstance(features, list) or len(features) != count * feature_dim:
        raise ValueError(f"features must be a flattened list of {count * feature_dim} numbers")
    for value in features:
        _finite(value, "features")
    return count


def count_cost(metric: str, payload, limits: dict) -> int:
    """按模型契约的计量单位校验 payload 并返回成本；bounds 为 None 表示不设界。"""
    if metric == "nnz":
        return count_nnz(payload, limits)
    if metric == "sequence_length":
        return count_sequence(payload, limits)
    if metric == "sample_count":
        return count_samples(payload, limits)
    raise ValueError(f"torch-predict does not meter cost metric {metric!r}")
