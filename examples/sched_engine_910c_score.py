"""910C score()/classify() 真机验收（平台无关的 score 入口链路）。

模型选择：默认 `bge-reranker-base`（`XLMRobertaForSequenceClassification`，
`num_labels=1`）。vLLM 0.20.2 的 `LLM.score` 要求 `runner="pooling"` 且
`num_labels == 1`；`Qwen3-Reranker-0.6B` 的 config 是 `Qwen3ForCausalLM`，
不满足 Scoring API 条件，用 `--probe-qwen3-reranker` 可单独记录该拒绝。

安全包络（沿用 P800 结论）：`enable_prefix_caching=False`、单次调用
`max_total_tokens=8192`（≤16384），eager 模式。

用法（容器内）：
    SCORE_MODEL_PATH=/models/bge-reranker-base \
        python examples/sched_engine_910c_score.py
"""

from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MODEL_PATH = os.environ.get("SCORE_MODEL_PATH", "/models/bge-reranker-base")
MODEL_ID = "BGE-Reranker"
QWEN3_RERANKER_PATH = os.environ.get("QWEN3_RERANKER_PATH", "/models/Qwen3-Reranker-0.6B")
MAX_MODEL_LEN = 1024
POLICY_BUCKETS = (64, 128, 256, 512, 1024)
MAX_BATCH = 8
MAX_TOTAL_TOKENS = 8192
# 32 条 doc token 目标，覆盖桶边界
DOC_LENGTHS = [
    8, 16, 24, 32, 48, 64, 96, 120, 127, 128, 129, 160, 192, 200, 240, 255,
    256, 257, 288, 320, 384, 448, 500, 511, 512, 72, 88, 144, 176, 272, 336, 400,
]


def build_llm(model_path: str):
    from vllm import LLM

    from dynamic_batching.vllm_compat import scoring_llm_options

    return LLM(
        model=model_path,
        **scoring_llm_options(),  # 0.20.x: runner="pooling"；0.21+: task="score"
        max_model_len=MAX_MODEL_LEN,
        dtype="float16",
        enforce_eager=True,
        enable_prefix_caching=False,  # 安全包络：不启用缓存命中路径
        gpu_memory_utilization=0.5,
    )


class ScoreExecutor:
    """`LLM.score` 执行器，接口与 `VllmEmbedExecutor` 对齐（embed 名保持）。"""

    def __init__(self, llm):
        from dynamic_batching.vllm_compat import load_metering_tokenizer

        self._llm = llm
        self._tokenizer = load_metering_tokenizer(llm)
        self._max_length = MAX_MODEL_LEN

    @property
    def max_length(self) -> int:
        return self._max_length

    @property
    def tokenizer(self):
        return self._tokenizer

    def token_count(self, payload) -> int:
        query, doc = payload
        # 与 vLLM 的 cross-encoder 拼接一致：[CLS] q [SEP] d [SEP]
        return len(self._tokenizer.encode(query)) + len(self._tokenizer.encode(doc)) + 3

    def embed(self, payloads):
        queries = [q for q, _ in payloads]
        docs = [d for _, d in payloads]
        outputs = self._llm.score(queries, docs, use_tqdm=False)
        if len(outputs) != len(payloads):
            raise RuntimeError(
                f"score returned {len(outputs)} results for {len(payloads)} pairs"
            )
        return [float(out.outputs.score) for out in outputs]


def fit_text(tokenizer, text: str, limit: int) -> str:
    words = text.split()
    while len(tokenizer.encode(" ".join(words))) > limit and len(words) > 1:
        words = words[:-1]
    return " ".join(words)


def build_pairs(executor) -> list[tuple[str, str]]:
    tokenizer = executor.tokenizer
    words = [f"w{j}" for j in range(1024)]
    pairs = []
    for i, target in enumerate(DOC_LENGTHS):
        query = fit_text(tokenizer, f"query{i} " + " ".join(
            words[(i * 13 + j) % 1024] for j in range(12)), 24)
        doc = fit_text(tokenizer, " ".join(
            words[(i * 29 + j) % 1024] for j in range(target)), target)
        pairs.append((query, doc))
    return pairs


def run_once(model_profiles, adapter, policy, requests, path_mode):
    from sched_engine import SchedulerEngine

    engine = SchedulerEngine(
        model_profiles=model_profiles,
        framework_adapter=adapter,
        device_profile=_device_profile(),
        policies=policy,
        path_mode=path_mode,
    )
    engine.submit_many(requests)
    return engine.run()


def _device_profile():
    from sched_engine.devices.registry import ASCEND_910C

    return ASCEND_910C


def assert_acceptance(report, n_requests: int):
    from sched_engine import PATH_SCHEDULED

    ids = [rid for rec in report.dispatch_records for rid in rec.request_ids]
    assert len(ids) == len(set(ids)) == n_requests, "每条请求恰好出现在一个批次"
    assert report.results.filled_count == n_requests
    scores = []
    for rid in ids:
        value = report.results.get(rid)
        assert isinstance(value, float), f"{rid} 结果不是标量分数: {type(value)}"
        assert math.isfinite(value), f"{rid} 分数非有限"
        scores.append(value)
    for rec in report.dispatch_records:
        assert rec.batch_size <= MAX_BATCH
        assert rec.total_tokens <= MAX_TOTAL_TOKENS
    if report.mode == PATH_SCHEDULED:
        assert report.dispatch_records, "scheduled 路径必须产生派发记录"
    return scores


def probe_qwen3_reranker():
    """记录 Qwen3-Reranker 在 vLLM 0.20.2 上的 score 可用性（预期拒绝）。"""
    from vllm import LLM

    from dynamic_batching.vllm_compat import scoring_llm_options

    try:
        llm = LLM(
            model=QWEN3_RERANKER_PATH,
            **scoring_llm_options(),
            max_model_len=512,
            dtype="float16",
            enforce_eager=True,
            enable_prefix_caching=False,
            gpu_memory_utilization=0.3,
        )
        out = llm.score(["q", "q"], ["d", "d"], use_tqdm=False)
        return f"unexpectedly worked: {[float(o.outputs.score) for o in out]}"
    except Exception as exc:  # noqa: BLE001 - 记录平台/接口拒绝原因
        return f"rejected: {type(exc).__name__}: {exc}"


def classify_probe(llm, pairs):
    """classify() 与 score() 共用 pooling 流水线，记录同权重上的输出形状。"""
    try:
        outputs = llm.classify([doc for _, doc in pairs[:4]], use_tqdm=False)
        probs = getattr(outputs[0].outputs, "probs", None)
        return (f"ok outputs={len(outputs)} "
                f"probs_len={len(probs) if probs is not None else 'n/a'}")
    except Exception as exc:  # noqa: BLE001
        return f"rejected: {type(exc).__name__}: {exc}"


def main() -> int:
    from sched_engine import PATH_LEGACY, PATH_SCHEDULED, SchedRequest
    from sched_engine.frameworks.vllm_embed import VllmEmbedFrameworkAdapter
    from sched_engine.models.registry import get_profile

    llm = build_llm(MODEL_PATH)
    executor = ScoreExecutor(llm)
    # 验收脚本内临时声明 verified；通过后再把 registry 画像落库并同步单测。
    profile = replace(
        get_profile(MODEL_ID),
        status="verified",
        verified_on=("vllm-score+ascend-910c",),
        default_model_version="base",
    )
    model_profiles = {MODEL_ID: profile}
    adapter = VllmEmbedFrameworkAdapter(executor)

    from dynamic_batching import BatchPolicy

    policy = BatchPolicy(
        model_id=MODEL_ID,
        policy_version="score-910c-v1",
        bucket_upper_bounds=POLICY_BUCKETS,
        max_batch_size=MAX_BATCH,
        max_total_tokens=MAX_TOTAL_TOKENS,
        max_wait_ms=50.0,
    )

    pairs = build_pairs(executor)
    costs = [executor.token_count(p) for p in pairs]
    print(f"pairs={len(pairs)} cost min/max={min(costs)}/{max(costs)} "
          f"model={MODEL_PATH}")

    orders = {
        "inorder": lambda i: i * 1_000_000,
        "reverse": lambda i: (31 - i) * 1_000_000,
        "interleaved": lambda i: ((i * 17) % 32) * 1_000_000,
    }

    def requests_for(arrival_fn):
        return [
            SchedRequest(
                request_id=f"s{i:02d}",
                model_id=MODEL_ID,
                payload=pair,
                arrival_mono_ns=arrival_fn(i),
                priority=1 if i % 2 else 0,
            )
            for i, pair in enumerate(pairs)
        ]

    used = {}
    for name, arrival_fn in orders.items():
        report = run_once(model_profiles, adapter, policy,
                          requests_for(arrival_fn), PATH_SCHEDULED)
        scores = assert_acceptance(report, len(pairs))
        reasons = {}
        for rec in report.dispatch_records:
            reasons[rec.dispatch_reason] = reasons.get(rec.dispatch_reason, 0) + 1
        used[name] = scores
        print(f"[{name:>11}] batches={len(report.dispatch_records)} seal={reasons} "
              f"results={report.results.filled_count} "
              f"score_range=[{min(scores):.4f},{max(scores):.4f}] "
              f"wall={report.wall_ms:.1f}ms")

    # legacy 对照 + 同口径重复调用确定性
    requests = requests_for(orders["interleaved"])
    legacy = run_once(model_profiles, adapter, policy, requests, PATH_LEGACY)
    scheduled = run_once(model_profiles, adapter, policy, requests, PATH_SCHEDULED)
    repeat = run_once(model_profiles, adapter, policy, requests, PATH_SCHEDULED)
    ids = [r.request_id for r in requests]
    diffs = [abs(legacy.results.get(rid) - scheduled.results.get(rid)) for rid in ids]
    repeat_diffs = [
        abs(scheduled.results.get(rid) - repeat.results.get(rid)) for rid in ids
    ]
    print(f"[  数值参考] legacy vs scheduled max_abs={max(diffs):.6f} "
          f"mean_abs={sum(diffs) / len(diffs):.6f}")
    print(f"[  确定性　] scheduled 重复调用 max_abs={max(repeat_diffs):.6f}")

    print(f"[  classify ] {classify_probe(llm, pairs)}")
    if os.environ.get("PROBE_QWEN3_RERANKER") == "1":
        print(f"[qwen3-probe] {probe_qwen3_reranker()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
