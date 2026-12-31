"""vLLM 计量 tokenizer 与 embed 的并发回归测试。

默认跳过：需要真实 vLLM 环境与本地 embedding 权重。设置
``FLAGSCHEDULER_VLLM_MODEL`` 指向本地模型目录后运行，例如昇腾 910C 容器内：

    FLAGSCHEDULER_VLLM_MODEL=/models/Qwen3-Embedding-0.6B \
        python -m pytest tests/test_vllm_embed_concurrency.py -q

回归背景：``VllmEmbedExecutor.token_count`` 与 ``LLM.embed`` 若共用
``llm.get_tokenizer()`` 的 Rust 对象，跨线程并发会抛
``RuntimeError: Already borrowed``；计量必须使用独立实例。
"""
import asyncio
import os

import pytest

MODEL_PATH = os.environ.get("FLAGSCHEDULER_VLLM_MODEL")

pytestmark = pytest.mark.skipif(
    not MODEL_PATH,
    reason="set FLAGSCHEDULER_VLLM_MODEL to a local embedding model path",
)


def test_metering_tokenizer_is_independent_of_llm_tokenizer():
    pytest.importorskip("transformers")
    from dynamic_batching.vllm_compat import load_metering_tokenizer

    sentinel = object()
    memory = {"calls": 0}

    class _ModelConfig:
        model = MODEL_PATH

    class _FakeLLM:
        model_config = _ModelConfig()

        def get_tokenizer(self):
            memory["calls"] += 1
            return sentinel

    tokenizer = load_metering_tokenizer(_FakeLLM())
    assert tokenizer is not sentinel, "metering must not reuse llm.get_tokenizer()"
    assert memory["calls"] == 0


def test_concurrent_count_and_embed_do_not_raise():
    pytest.importorskip("vllm")
    from vllm import LLM

    from dynamic_batching import VllmEmbedExecutor
    from dynamic_batching.vllm_compat import pooling_llm_options

    llm = LLM(
        model=MODEL_PATH,
        **pooling_llm_options(),
        max_model_len=512,
        enforce_eager=True,
    )
    executor = VllmEmbedExecutor(llm)
    texts = ["hello world", "你好，世界"]

    async def run():
        task = asyncio.create_task(asyncio.to_thread(executor.embed, texts))
        encodes = 0
        while not task.done():
            executor.token_count("hello world " * 20)
            encodes += 1
            await asyncio.sleep(0)
        return task.result(), encodes

    vectors, encodes = asyncio.run(run())
    assert len(vectors) == len(texts)
    assert encodes > 0, "the metering loop never overlapped with embed"
