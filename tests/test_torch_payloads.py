"""torch-predict 输入契约：schema、同源计量与 zoo 白名单（无 torch 依赖）。"""
import pytest

from flagscheduler import torch_payloads as P


NNZ_LIMITS = {"max_field": 4, "max_id": 100, "dense_dim": 2}
SEQ_LIMITS = {"max_item": 50, "max_cate": 10}
SAMPLE_LIMITS = {"feature_dim": 3}


def nnz_payload(nnz=2, indices=None, values=None, **extra):
    return {"nnz": nnz,
            "indices": indices if indices is not None else [[0, 1], [2, 9]],
            "values": values if values is not None else [1.0, 0.5],
            "dense": [1.0, 2.0], **extra}


class TestModelSpec:
    def test_zoo_resolved_and_whitelisted(self):
        assert P.resolve_model_spec({"zoo": "deepfm"}) == ("zoo", "deepfm")

    def test_unknown_zoo_rejected(self):
        with pytest.raises(ValueError, match="unknown zoo"):
            P.resolve_model_spec({"zoo": "dien"})

    def test_model_requires_python_prefix(self):
        with pytest.raises(ValueError, match="python:"):
            P.resolve_model_spec({"model": "somewhere.DeepFM"})

    def test_zoo_and_model_are_exclusive(self):
        with pytest.raises(ValueError, match="exactly one"):
            P.resolve_model_spec({"zoo": "deepfm", "model": "python:m.F"})
        with pytest.raises(ValueError, match="exactly one"):
            P.resolve_model_spec({})

    def test_zoo_must_match_contract(self):
        P.validate_zoo_contract("deepfm", "DeepFM")
        with pytest.raises(ValueError, match="implements contract"):
            P.validate_zoo_contract("deepfm", "DCN")


class TestDims:
    def test_deepfm_dims(self):
        P.validate_dims("deepfm", {"fields": 4, "vocab": 100, "embed_dim": 8, "dnn": [16, 8]})
        P.validate_dims("deepfm", {"fields": 4, "vocab": 100, "embed_dim": 8, "dnn": [16], "dense_dim": 0})
        with pytest.raises(ValueError, match="dims.dnn"):
            P.validate_dims("deepfm", {"fields": 4, "vocab": 100, "embed_dim": 8, "dnn": []})

    def test_unknown_dims_field_rejected(self):
        with pytest.raises(ValueError, match="unknown dims fields"):
            P.validate_dims("din", {"item_vocab": 10, "cate_vocab": 5, "embed_dim": 4,
                                    "dnn": [8], "vocab": 10})

    def test_mmoe_tasks_need_two_heads(self):
        good = {"feature_dim": 8, "experts": 3, "expert_dim": 8, "tasks": ["ctr", "cvr"], "tower_dim": 8}
        P.validate_dims("mmoe", good)
        with pytest.raises(ValueError, match="tasks"):
            P.validate_dims("mmoe", {**good, "tasks": ["ctr"]})

    def test_zoo_limits_derived_from_dims(self):
        limits = P.zoo_limits("deepfm", {"fields": 4, "vocab": 100, "embed_dim": 8,
                                          "dnn": [16], "dense_dim": 2})
        assert limits == {"max_field": 4, "max_id": 100, "dense_dim": 2}


class TestNnzMetering:
    def test_count_matches_declaration(self):
        assert P.count_nnz(nnz_payload(), NNZ_LIMITS) == 2

    def test_mismatched_lengths_rejected(self):
        with pytest.raises(ValueError, match="equal nnz"):
            P.count_nnz(nnz_payload(nnz=3), NNZ_LIMITS)

    def test_out_of_range_ids_rejected_before_device(self):
        with pytest.raises(ValueError, match="exceeds bound"):
            P.count_nnz(nnz_payload(indices=[[0, 100], [2, 9]]), NNZ_LIMITS)
        with pytest.raises(ValueError, match="exceeds bound"):
            P.count_nnz(nnz_payload(indices=[[4, 1], [2, 9]]), NNZ_LIMITS)

    def test_nonfinite_values_rejected(self):
        with pytest.raises(ValueError, match="finite"):
            P.count_nnz(nnz_payload(values=[1.0, float("inf")]), NNZ_LIMITS)

    def test_dense_required_when_configured(self):
        without_dense = {"nnz": 2, "indices": [[0, 1], [2, 9]], "values": [1.0, 0.5]}
        with pytest.raises(ValueError, match="required"):
            P.count_nnz(without_dense, NNZ_LIMITS)

    def test_dense_shape_enforced(self):
        with pytest.raises(ValueError, match="dense"):
            P.count_nnz(nnz_payload(dense=[1.0]), NNZ_LIMITS)
        no_dense = {"max_field": 4, "max_id": 100, "dense_dim": 0}
        with pytest.raises(ValueError, match="dense_dim is 0"):
            P.count_nnz(nnz_payload(dense=[1.0, 2.0]), no_dense)

    def test_unknown_fields_rejected(self):
        with pytest.raises(ValueError, match="unknown"):
            P.count_nnz(nnz_payload(extra=1), NNZ_LIMITS)


class TestSequenceMetering:
    def payload(self, **overrides):
        base = {"sequence_length": 2, "target_item": 3, "target_cate": 4,
                "item_ids": [1, 2], "cate_ids": [0, 1]}
        base.update(overrides)
        return base

    def test_count_matches_declaration(self):
        assert P.count_sequence(self.payload(), SEQ_LIMITS) == 2

    def test_sequence_lengths_must_agree(self):
        with pytest.raises(ValueError, match="length"):
            P.count_sequence(self.payload(sequence_length=3), SEQ_LIMITS)

    def test_id_bounds_enforced(self):
        with pytest.raises(ValueError, match="exceeds bound"):
            P.count_sequence(self.payload(item_ids=[50, 1]), SEQ_LIMITS)
        with pytest.raises(ValueError, match="exceeds bound"):
            P.count_sequence(self.payload(cate_ids=[0, 10]), SEQ_LIMITS)
        with pytest.raises(ValueError, match="exceeds bound"):
            P.count_sequence(self.payload(target_item=50), SEQ_LIMITS)


class TestSampleMetering:
    def payload(self, **overrides):
        base = {"sample_count": 2, "features": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]}
        base.update(overrides)
        return base

    def test_count_matches_features_length(self):
        assert P.count_samples(self.payload(), SAMPLE_LIMITS) == 2

    def test_flattened_length_must_match(self):
        with pytest.raises(ValueError, match="flattened"):
            P.count_samples(self.payload(features=[0.1, 0.2]), SAMPLE_LIMITS)

    def test_missing_feature_dim_rejected(self):
        with pytest.raises(ValueError, match="feature_dim"):
            P.count_samples(self.payload(), {})


def test_count_cost_dispatch_and_unknown_metric():
    assert P.count_cost("nnz", nnz_payload(), NNZ_LIMITS) == 2
    with pytest.raises(ValueError, match="does not meter"):
        P.count_cost("token_length", "text", {})
