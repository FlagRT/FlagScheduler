"""版本兼容辅助的纯逻辑测试（不需要安装 vLLM）。"""
import pytest

from dynamic_batching.vllm_compat import pooling_option_for, scoring_option_for


def test_task_style_build():
    # vLLM 0.21+：EngineArgs 有 task
    assert pooling_option_for({"model", "task"}) == {"task": "embed"}


def test_runner_style_build():
    # vLLM 0.20.x：EngineArgs 有 runner、没有 task
    assert pooling_option_for({"model", "runner"}) == {"runner": "pooling"}


def test_both_present_prefers_task():
    assert pooling_option_for({"model", "task", "runner"}) == {"task": "embed"}


def test_unknown_build_is_rejected():
    with pytest.raises(RuntimeError, match="neither 'task' nor 'runner'"):
        pooling_option_for({"model"})


def test_scoring_task_style_build():
    # vLLM 0.21+：任务入口用 task="score"
    assert scoring_option_for({"model", "task"}) == {"task": "score"}


def test_scoring_runner_style_build():
    # vLLM 0.20.x：score/classify 复用 pooling runner
    assert scoring_option_for({"model", "runner"}) == {"runner": "pooling"}


def test_scoring_unknown_build_is_rejected():
    with pytest.raises(RuntimeError, match="neither 'task' nor 'runner'"):
        scoring_option_for({"model"})
