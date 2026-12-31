"""画像层：策略模板可直接被 parse_config 接受；配置扩展字段校验。"""
import json
from pathlib import Path

import pytest

from flagscheduler.config import parse_config
from flagscheduler.profiles import all_family_templates, capability_matrix, explain, policy_template
from sched_engine.models.registry import all_profiles

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/flagscheduler.mock.json"


def test_every_contract_template_is_parseable():
    profiles = all_profiles()
    assert len(profiles) == 15
    for profile in profiles:
        draft = policy_template(profile.model_id)
        config = parse_config({"schema_version": 1, "bindings": [draft]})
        assert config.bindings[0].model == profile.model_id
        assert config.bindings[0].policy["bucket_upper_bounds"]


def test_backend_suggestion_follows_task_and_zoo_coverage():
    assert policy_template("Qwen/Qwen3-Embedding-0.6B")["backend"] == "vllm-embed"
    assert policy_template("DeepFM")["backend"] == "torch-predict"
    # zoo 未覆盖的 predict 契约与 rerank 任务回落 mock（协议链路可用）
    assert policy_template("BST")["backend"] == "mock"
    assert policy_template("Qwen/Qwen3-Reranker-0.6B")["backend"] == "mock"
    assert "zoo" in explain("BST")


def test_metric_families_get_distinct_templates():
    assert all_family_templates()["token_length"]["bucket_upper_bounds"] == [64, 256, 1024, 2048]
    assert policy_template("MMoE")["policy"]["policy_version"] == "family-sample-v1"


def test_unknown_contract_rejected_with_registry_listing():
    with pytest.raises(ValueError, match="unknown model contract"):
        policy_template("GPT-4")


def test_capability_matrix_reads_runtime_snapshot():
    import asyncio
    from flagscheduler.runtime import NodeRuntime

    async def scenario():
        node = NodeRuntime(parse_config(json.loads(EXAMPLE.read_text())))
        await node.start()
        try:
            matrix = capability_matrix(node)
            assert {entry["binding_id"] for entry in matrix} == {"qwen-embed", "din"}
            assert all(entry["backend"] == "mock" for entry in matrix)
        finally:
            await node.stop()
    asyncio.run(asyncio.wait_for(scenario(), 5))


class TestConfigExtensions:
    def test_planner_options_passthrough_and_validation(self):
        from flagscheduler.planner import build_planner

        data = json.loads(EXAMPLE.read_text())
        data["planner_options"] = {"stats_maxlen": 64}
        config = parse_config(data)
        assert config.planner_options == {"stats_maxlen": 64}
        assert build_planner(config, clock=lambda: 0).stats.maxlen == 64
        # 白名单在 build_planner 校验（config 只验类型），未知键显式报错
        data["planner_options"] = {"bogus": 1}
        with pytest.raises(ValueError, match="unknown batch-coordinator options"):
            build_planner(parse_config(data), clock=lambda: 0)

    def test_event_log_validated(self):
        data = json.loads(EXAMPLE.read_text())
        data["event_log"] = ".tmp/events/demo.jsonl"
        assert parse_config(data).event_log.endswith("demo.jsonl")
        data["event_log"] = 5
        with pytest.raises(ValueError, match="event_log"):
            parse_config(data)

    def test_aging_policy_fields_parse_through(self):
        data = json.loads(EXAMPLE.read_text())
        data["bindings"][0]["policy"].update(
            {"aging_slope_ms": 25.0, "aging_max_boost": 4})
        config = parse_config(data)
        assert config.bindings[0].policy["aging_max_boost"] == 4
        bad = json.loads(EXAMPLE.read_text())
        bad["bindings"][0]["policy"]["aging_max_boost"] = 4  # 缺 slope
        with pytest.raises(ValueError, match="aging"):
            parse_config(bad)
