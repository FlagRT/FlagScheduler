"""Open Inference Protocol V2 张量 ↔ FlagScheduler 内部请求（纯标准库）。

一个 V2 推理请求可以携带多条输入（例如一批文本）。这里把每条输入拆成**一个独立的
内部请求**交给 NodeRuntime：每条请求各自经历接纳、排队、组批器选中、提交引擎、
完成；引擎型后端因此拿到的是一组并发候选，而不是一个外层预先排好的批。响应再按
输入顺序拼回张量。

codec 只做三件事：校验输入名、类型、形状与取值；把张量元素翻译成后端 payload；
把后端输出翻译回输出张量。不建队列、不做调度、不选择设备。

张量对象是鸭子类型（``name`` / ``datatype`` / ``shape`` / ``data``），既能接 KServe
的 ``InferInput``，也能在没有 KServe 的环境里单测。
"""
from __future__ import annotations

import math
from typing import Any

TEXT_INPUT = "text"
EMBEDDING_OUTPUT = "embedding"
SEQUENCE_INPUTS = ("sequence_length", "item_ids", "cate_ids", "target_item", "target_cate")
SCORE_OUTPUT = "score"


class InputError(ValueError):
    """OIP V2 的 400：输入名、类型、形状或取值不合法（服务层翻译成协议错误）。"""


def _reject_unknown(tensors, allowed) -> None:
    unknown = sorted({tensor.name for tensor in tensors} - set(allowed))
    if unknown:
        raise InputError(f"unknown input tensor(s) {unknown}; expected {sorted(allowed)}")


def _tensor(tensors, name):
    for tensor in tensors:
        if tensor.name == name:
            return tensor
    raise InputError(f"missing input tensor {name!r}")


def _check_datatype(tensor, expected: str) -> None:
    actual = str(getattr(tensor, "datatype", "")).upper()
    if actual != expected:
        raise InputError(f"input {tensor.name!r} must have datatype {expected}, got {actual or '?'}")


def _count(shape, actual: int, name: str) -> int:
    """一维张量的元素个数：形状写成 [-1] 时由 data 决定，否则必须与 data 长度一致。"""
    if not isinstance(shape, (list, tuple)) or len(shape) != 1:
        raise InputError(f"input {name!r} must be a rank-1 tensor, got shape {list(shape) if isinstance(shape, (list, tuple)) else shape}")
    declared = shape[0]
    if declared == -1:
        return actual
    if not isinstance(declared, int) or isinstance(declared, bool) or declared < 0:
        raise InputError(f"input {name!r} has invalid shape {list(shape)}")
    if declared != actual:
        raise InputError(f"input {name!r} declares shape [{declared}] but carries {actual} elements")
    return actual


def _ints(tensor) -> list[int]:
    data = tensor.data
    if not isinstance(data, list):
        raise InputError(f"input {tensor.name!r} must carry a JSON array of integers")
    for index, value in enumerate(data):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise InputError(f"{tensor.name}[{index}] must be a nonnegative integer, got {value!r}")
    return list(data)


def _fixed(tensor, expected: int) -> list[int]:
    values = _ints(tensor)
    _count(tensor.shape, len(values), tensor.name)
    if len(values) != expected:
        raise InputError(f"input {tensor.name!r} must carry {expected} elements, got {len(values)}")
    return values


def _finite(value, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"backend returned a non-finite {context}: {value!r}")
    return float(value)


class EmbeddingCodec:
    """文本 → 向量：输入 ``text`` (BYTES, [-1])，输出 ``embedding`` (FP32, [n, dim])。"""

    name = "embedding"
    task = "embed"

    def input_metadata(self) -> list[dict]:
        return [{"name": TEXT_INPUT, "datatype": "BYTES", "shape": [-1]}]

    def output_metadata(self) -> list[dict]:
        return [{"name": EMBEDDING_OUTPUT, "datatype": "FP32", "shape": [-1, -1]}]

    def decode(self, tensors) -> list[str]:
        _reject_unknown(tensors, {TEXT_INPUT})
        tensor = _tensor(tensors, TEXT_INPUT)
        _check_datatype(tensor, "BYTES")
        texts = tensor.data
        if not isinstance(texts, list):
            raise InputError(f"input {TEXT_INPUT!r} must carry a JSON array of strings")
        if _count(tensor.shape, len(texts), TEXT_INPUT) == 0:
            raise InputError(f"input {TEXT_INPUT!r} must contain at least one text")
        for index, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise InputError(f"{TEXT_INPUT}[{index}] must be a nonempty string")
        return list(texts)

    def encode(self, outputs) -> list[dict]:
        vectors = outputs
        dimension = len(vectors[0])
        flat = []
        for index, vector in enumerate(vectors):
            if len(vector) != dimension:
                raise ValueError(f"embedding {index} has {len(vector)} dims, expected {dimension}")
            flat.extend(_finite(value, f"embedding element ({index})") for value in vector)
        return [{"name": EMBEDDING_OUTPUT, "datatype": "FP32",
                 "shape": [len(vectors), dimension], "data": flat}]


class BehaviorSequenceCodec:
    """DIN 行为序列特征 → CTR 分值。

    输入全部为 INT64：``sequence_length`` [n]、``item_ids`` [ΣL]、``cate_ids`` [ΣL]、
    ``target_item`` [n]、``target_cate`` [n]；变长序列拼接存放，由 ``sequence_length``
    切分。输出 ``score`` (FP32, [n, 1])。词表边界由 torch-predict 后端按 binding 的
    dims 校验（同源计量），这里只查类型、形状与长度一致性。
    """

    name = "din-sequence"
    task = "predict"

    def input_metadata(self) -> list[dict]:
        return [
            {"name": "sequence_length", "datatype": "INT64", "shape": [-1]},
            {"name": "item_ids", "datatype": "INT64", "shape": [-1]},
            {"name": "cate_ids", "datatype": "INT64", "shape": [-1]},
            {"name": "target_item", "datatype": "INT64", "shape": [-1]},
            {"name": "target_cate", "datatype": "INT64", "shape": [-1]},
        ]

    def output_metadata(self) -> list[dict]:
        return [{"name": SCORE_OUTPUT, "datatype": "FP32", "shape": [-1, 1]}]

    def decode(self, tensors) -> list[dict[str, Any]]:
        _reject_unknown(tensors, SEQUENCE_INPUTS)
        # 先校验 sequence_length 本身：它决定其余张量应当有多少元素。
        view = _tensor(tensors, "sequence_length")
        _check_datatype(view, "INT64")
        lengths = _ints(view)
        _count(view.shape, len(lengths), "sequence_length")
        if not lengths:
            raise InputError("input 'sequence_length' must contain at least one sample")
        if any(length < 1 for length in lengths):
            raise InputError("sequence_length elements must be >= 1")
        views = {name: _tensor(tensors, name) for name in SEQUENCE_INPUTS
                 if name != "sequence_length"}
        for view in views.values():
            _check_datatype(view, "INT64")
        items, cates = _ints(views["item_ids"]), _ints(views["cate_ids"])
        _count(views["item_ids"].shape, len(items), "item_ids")
        _count(views["cate_ids"].shape, len(cates), "cate_ids")
        total = sum(lengths)
        if len(items) != total or len(cates) != total:
            raise InputError(
                f"item_ids/cate_ids must carry {total} elements (sum of sequence_length); "
                f"got {len(items)} and {len(cates)}")
        target_items = _fixed(views["target_item"], len(lengths))
        target_cates = _fixed(views["target_cate"], len(lengths))
        payloads, start = [], 0
        for index, length in enumerate(lengths):
            payloads.append({"sequence_length": length,
                             "item_ids": items[start:start + length],
                             "cate_ids": cates[start:start + length],
                             "target_item": target_items[index],
                             "target_cate": target_cates[index]})
            start += length
        return payloads

    def encode(self, outputs) -> list[dict]:
        return [{"name": SCORE_OUTPUT, "datatype": "FP32", "shape": [len(outputs), 1],
                 "data": [_finite(score, "score") for score in outputs]}]


CODECS = {"embedding": EmbeddingCodec, "din-sequence": BehaviorSequenceCodec}


def codec_for(name: str, task: str):
    """按名字取 codec，并核对其任务与模型契约一致；对不上显式报错。"""
    codec = CODECS.get(name)
    if codec is None:
        raise ValueError(f"unknown codec {name!r}; available: {sorted(CODECS)}")
    if codec.task != task:
        raise ValueError(f"codec {name!r} serves {codec.task} tasks; this binding is a {task} model")
    return codec()
