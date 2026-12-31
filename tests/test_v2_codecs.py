"""OIP V2 张量 ↔ 内部请求的适配（不依赖 KServe，不依赖设备）。"""
from types import SimpleNamespace

import pytest

from flagscheduler.v2 import codecs
from flagscheduler.v2.codecs import (BehaviorSequenceCodec, EmbeddingCodec, InputError,
                                     codec_for)


def tensor(name, data, datatype="INT64", shape=(-1,)):
    return SimpleNamespace(name=name, datatype=datatype, shape=list(shape), data=data)


def test_embedding_input_decodes_to_one_text_per_internal_request():
    codec = EmbeddingCodec()
    assert codec.decode([tensor("text", ["a", "b c"], "BYTES")]) == ["a", "b c"]
    assert codec.decode([tensor("text", ["a", "b"], "BYTES", shape=[2])]) == ["a", "b"]
    assert codec.input_metadata() == [{"name": "text", "datatype": "BYTES", "shape": [-1]}]


def test_embedding_output_is_one_fp32_tensor_in_input_order():
    codec = EmbeddingCodec()
    assert codec.encode([[0.5, -1.0], [0.25, 2.0]]) == [
        {"name": "embedding", "datatype": "FP32", "shape": [2, 2], "data": [0.5, -1.0, 0.25, 2.0]}]
    assert codec.output_metadata() == [{"name": "embedding", "datatype": "FP32", "shape": [-1, -1]}]


@pytest.mark.parametrize("tensors, message", [
    ([], r"missing input tensor 'text'"),
    ([tensor("texts", ["a"], "BYTES")], "unknown input tensor"),
    ([tensor("text", ["a"], "FP32")], "must have datatype BYTES"),
    ([tensor("text", ["a"], "BYTES", shape=[3])], r"declares shape \[3\] but carries 1"),
    ([tensor("text", ["a"], "BYTES", shape=[1, 1])], "rank-1"),
    ([tensor("text", [], "BYTES")], "at least one text"),
    ([tensor("text", ["ok", "  "], "BYTES")], r"text\[1\] must be a nonempty string"),
    ([tensor("text", [7], "BYTES")], r"text\[0\] must be a nonempty string"),
    ([tensor("text", "abc", "BYTES")], "JSON array of strings"),
])
def test_embedding_rejects_invalid_input_with_a_specific_reason(tensors, message):
    with pytest.raises(InputError, match=message):
        EmbeddingCodec().decode(tensors)


def test_embedding_output_rejects_ragged_or_non_finite_vectors():
    with pytest.raises(ValueError, match="dims"):
        EmbeddingCodec().encode([[1.0], [1.0, 2.0]])
    with pytest.raises(ValueError, match="non-finite"):
        EmbeddingCodec().encode([[float("nan")]])


def sample(lengths, items=None, cates=None):
    items = list(range(sum(lengths))) if items is None else items
    cates = [value % 7 for value in items] if cates is None else cates
    return [tensor("sequence_length", lengths),
            tensor("item_ids", items, shape=[len(items)]),
            tensor("cate_ids", cates),
            tensor("target_item", [100, 101][:len(lengths)] if len(lengths) <= 2 else list(range(len(lengths)))),
            tensor("target_cate", [3, 4][:len(lengths)] if len(lengths) <= 2 else [1] * len(lengths))]


def test_din_input_splits_padded_free_sequences_by_sequence_length():
    payloads = BehaviorSequenceCodec().decode(sample([3, 1, 2]))
    assert [p["sequence_length"] for p in payloads] == [3, 1, 2]
    assert payloads[0] == {"sequence_length": 3, "item_ids": [0, 1, 2], "cate_ids": [0, 1, 2],
                           "target_item": 0, "target_cate": 1}
    assert payloads[1]["item_ids"] == [3] and payloads[2]["cate_ids"] == [4, 5]
    for name in ("sequence_length", "item_ids", "cate_ids", "target_item", "target_cate"):
        assert all(name in payload for payload in payloads)  # 与 torch-predict 的 payload 契约同名
    assert BehaviorSequenceCodec().input_metadata() == [
        {"name": "sequence_length", "datatype": "INT64", "shape": [-1]},
        {"name": "item_ids", "datatype": "INT64", "shape": [-1]},
        {"name": "cate_ids", "datatype": "INT64", "shape": [-1]},
        {"name": "target_item", "datatype": "INT64", "shape": [-1]},
        {"name": "target_cate", "datatype": "INT64", "shape": [-1]}]


def test_din_output_is_one_score_per_sample():
    assert BehaviorSequenceCodec().encode([0.25, 0.75]) == [
        {"name": "score", "datatype": "FP32", "shape": [2, 1], "data": [0.25, 0.75]}]
    with pytest.raises(ValueError, match="non-finite"):
        BehaviorSequenceCodec().encode([float("inf")])


@pytest.mark.parametrize("tensors, message", [
    (sample([2, 1])[:1] + sample([2, 1])[2:], "missing input tensor 'item_ids'"),
    (sample([2]) + [tensor("extra", [1])], "unknown input tensor"),
    ([tensor("sequence_length", [1.5])], "must be a nonnegative integer"),
    ([tensor("sequence_length", [True])], "must be a nonnegative integer"),
    ([tensor("sequence_length", [-1])], "must be a nonnegative integer"),
    ([tensor("sequence_length", [])], "at least one sample"),
    (sample([0, 2]), "must be >= 1"),
    ([tensor("sequence_length", [2, 2]), tensor("item_ids", [1, 2]), tensor("cate_ids", [1, 2]),
      tensor("target_item", [1, 2]), tensor("target_cate", [1, 2])], "must carry 4 elements"),
    ([tensor("sequence_length", [2, 2]), tensor("item_ids", [1, 2, 3, 4], datatype="INT32"),
      tensor("cate_ids", [1, 2, 3, 4]), tensor("target_item", [1, 2]), tensor("target_cate", [1, 2])],
     "must have datatype INT64"),
    # sequence_length [2] 是 1 个样本、长度 2：目标张量应当只有 1 个元素。
    ([tensor("sequence_length", [2]), tensor("item_ids", [1, 2]), tensor("cate_ids", [1, 2]),
      tensor("target_item", [1, 2]), tensor("target_cate", [1])], r"input 'target_item' must carry 1 elements, got 2"),
])
def test_din_rejects_invalid_input_with_a_specific_reason(tensors, message):
    with pytest.raises(InputError, match=message):
        BehaviorSequenceCodec().decode(tensors)


def test_codec_must_match_the_model_task():
    assert isinstance(codec_for("embedding", "embed"), EmbeddingCodec)
    assert isinstance(codec_for("din-sequence", "predict"), BehaviorSequenceCodec)
    with pytest.raises(ValueError, match="unknown codec"):
        codec_for("rerank", "embed")
    with pytest.raises(ValueError, match="serves predict tasks"):
        codec_for("din-sequence", "embed")
    assert set(codecs.CODECS) == {"embedding", "din-sequence"}
