"""组批矩阵对照：A 直连 / B 不分组 / C 长度分桶，按 batch 档位多轮重复。

与 ``bench_embedding_batching.py`` 共用负载生成与单轮执行逻辑，但：

- 同一个 batch 档位同时跑 B（只封口、不分组）与 C（分桶），便于区分
  “外层切批次数”与“长度分桶”各自的影响；
- 每个配置先预热一轮再测 ``--rounds`` 轮，输出逐轮与中位数；
- 以 A 的同一轮次为数值基线，并额外给出 A 自身跨轮漂移作为平台噪声下限；
- ``--modes`` 只跑需要的配置，``--pipelined-workers`` 走独立的并发实验
  （外层批次由线程池并发提交）。注意：vLLM 的同步 ``LLM.embed`` 不是线程
  安全的，并发提交可能挂起；该模式仅用于
  复现/记录该限制，真正的并发需要 AsyncLLMEngine 或服务化部署。

用法（NPU）：

    python benchmarks/bench_matrix_compare.py \
        --executor vllm --model /models/Qwen3-Embedding-0.6B \
        --num 192 --rounds 3 --batches 32,64,128 \
        --max-input-tokens 2048 --enforce-eager \
        --out-dir artifacts/npu_matrix

只在 CPU 校验脚本逻辑时用 ``--executor fake``。
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dynamic_batching import BatchPolicy, DynamicBatchEmbedder, FakeEmbedExecutor
from dynamic_batching.observability import summarize_records
from dynamic_batching.vllm_compat import pooling_llm_options
from dynamic_batching.vllm_embed_adapter import VllmEmbedExecutor

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench_embedding_batching as base  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--executor", choices=("vllm", "fake"), default="vllm")
    p.add_argument("--model", default="/models/Qwen3-Embedding-0.6B")
    p.add_argument("--scenario", default="mixed")
    p.add_argument("--num", type=int, default=192)
    p.add_argument("--seed", type=int, default=20260923)
    p.add_argument("--max-input-tokens", type=int, default=2048)
    p.add_argument("--bounds", default="64,128,256,512,1024,2048")
    p.add_argument("--batches", default="32,64,128",
                   help="外层 batch 档位，逗号分隔；A 不受此限制")
    p.add_argument("--max-total-tokens", type=int, default=32768)
    p.add_argument("--max-wait-ms", type=float, default=50.0)
    p.add_argument("--max-padding-ratio", type=float, default=None)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--warmup", type=int, default=1, help="每个配置的预热轮数")
    p.add_argument("--modes", default="A,B,C", help="要跑的配置前缀，逗号分隔")
    p.add_argument("--pipelined-workers", type=int, default=0,
                   help=">0 时只跑并发实验：按第一个 batch 档位切块，线程池并发提交")
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--enable-prefix-caching", action="store_true")
    p.add_argument("--fake-fixed-ms", type=float, default=10.0)
    p.add_argument("--fake-per-token-ms", type=float, default=0.002)
    p.add_argument("--out-dir", default=str(Path(__file__).parent / "results" / "matrix"))
    return p.parse_args()


def build_executor(args):
    if args.executor == "fake":
        return FakeEmbedExecutor(fixed_cost_ms=args.fake_fixed_ms,
                                 per_token_ms=args.fake_per_token_ms,
                                 padding_aware=True)
    from vllm import LLM

    llm = LLM(
        model=args.model,
        **pooling_llm_options(),
        max_model_len=max(args.max_input_tokens, 4096),
        enable_prefix_caching=args.enable_prefix_caching,
        enforce_eager=args.enforce_eager,
    )
    return VllmEmbedExecutor(llm)


def build_items(args, executor):
    ns = argparse.Namespace(
        num=args.num, scenario=args.scenario, seed=args.seed,
        max_input_tokens=args.max_input_tokens,
    )
    return base.finalize_items(ns, executor, base.build_items(ns))


def make_policies(args, batch_size: int):
    bounds = sorted({int(x) for x in args.bounds.split(",") if x.strip()})
    if bounds[-1] < args.max_input_tokens:
        bounds.append(args.max_input_tokens)
    common = dict(
        model_id="Qwen3-Embedding-0.6B",
        max_batch_size=batch_size,
        max_total_tokens=args.max_total_tokens,
        max_wait_ms=args.max_wait_ms,
        max_padding_ratio=args.max_padding_ratio,
    )
    policy_b = BatchPolicy(policy_version=f"B-b{batch_size}",
                           bucket_upper_bounds=(args.max_input_tokens,), **common)
    policy_c = BatchPolicy(policy_version=f"C-b{batch_size}",
                           bucket_upper_bounds=tuple(bounds), **common)
    return policy_b, policy_c


def run_once(mode: str, executor, policy, items):
    return base.run_mode(mode, executor, policy, [items], 0.0)


def summarize_run(run) -> dict:
    summary = run["batch_summary"]
    return {
        "requests_per_s": run["requests_per_s"],
        "wall_ms": run["wall_ms"],
        "e2e_p50_ms": run["e2e_ms"]["p50"],
        "e2e_p95_ms": run["e2e_ms"]["p95"],
        "e2e_p99_ms": run["e2e_ms"]["p99"],
        "queue_p50_ms": run["queue_ms"]["p50"],
        "batches": summary.get("num_batches", 0),
        "batch_p50": summary.get("batch_size", {}).get("p50"),
        "padding_avg": summary.get("padding_ratio", {}).get("avg"),
        "requests": len(run["timings"]),
    }


def median_summary(rounds: list[dict]) -> dict:
    keys = [k for k in rounds[0] if k != "requests"]
    out = {}
    for key in keys:
        values = [r[key] for r in rounds if r[key] is not None]
        out[key] = statistics.median(values) if values else None
    return out


def run_pipelined(executor, items, chunk_size: int, workers: int) -> dict:
    chunks = [items[i:i + chunk_size] for i in range(0, len(items), chunk_size)]

    def work(chunk):
        start = time.monotonic_ns()
        result = DynamicBatchEmbedder(executor, None, model_version="0.6b",
                                      execution_profile="pipelined").run(chunk)
        wall = (time.monotonic_ns() - start) / 1e6
        return result, wall

    started = time.monotonic_ns()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        outcomes = list(pool.map(work, chunks))
    wall_ms = (time.monotonic_ns() - started) / 1e6
    timings, vectors, records = {}, {}, []
    for result, _ in outcomes:
        timings.update(result.timings)
        vectors.update(result.vectors)
        records.extend(result.dispatch_records)
    return {
        "mode": f"P{workers}x{chunk_size}",
        "wall_ms": wall_ms,
        "requests_per_s": len(timings) / (wall_ms / 1000.0),
        "e2e_ms": {
            "p50": base.percentile([t.e2e_ms for t in timings.values()], 50),
            "p95": base.percentile([t.e2e_ms for t in timings.values()], 95),
            "p99": base.percentile([t.e2e_ms for t in timings.values()], 99),
        },
        "queue_ms": {"p50": base.percentile([t.queue_ms for t in timings.values()], 50)},
        "batch_summary": summarize_records(records),
        "timings": timings,
        "vectors": vectors,
        "chunks": len(chunks),
    }


def fmt(value, digits=1):
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def print_table(results: dict) -> None:
    header = (f"{'config':<10}{'req/s':>9}{'p50':>9}{'p95':>9}{'p99':>9}"
              f"{'batches':>9}{'bs_p50':>8}{'pad':>7}{'vsA_maxabs':>12}{'vsA_cos':>10}")
    print("\n=== 组批矩阵（中位数，n=%d）===" % results["meta"]["num"])
    print(header)
    for name, entry in results["configs"].items():
        s, cmp_ = entry["summary"], entry.get("vs_a", {})
        print(f"{name:<10}{fmt(s['requests_per_s']):>9}{fmt(s['e2e_p50_ms']):>9}"
              f"{fmt(s['e2e_p95_ms']):>9}{fmt(s['e2e_p99_ms']):>9}"
              f"{fmt(s['batches'], 0):>9}{fmt(s['batch_p50'], 0):>8}"
              f"{fmt(s['padding_avg'], 3):>7}"
              f"{fmt(cmp_.get('max_abs_diff'), 6):>12}"
              f"{fmt(cmp_.get('min_cosine'), 6):>10}")
    if results.get("noise"):
        n = results["noise"][0]
        print(f"\n平台噪声（A 自身跨轮）：max_abs={fmt(n['max_abs_diff'], 6)} "
              f"min_cos={fmt(n['min_cosine'], 6)}")


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    executor = build_executor(args)
    items = build_items(args, executor)
    print(f"负载：{len(items)} 条，executor={args.executor}，rounds={args.rounds}")

    if args.pipelined_workers > 0:
        chunk = int(args.batches.split(",")[0])
        record = {"meta": {"executor": args.executor, "num": args.num,
                           "workers": args.pipelined_workers, "chunk": chunk},
                  "configs": {}}
        for warm in range(args.warmup):
            print(f"预热并发实验 {warm + 1}/{args.warmup}")
            run_pipelined(executor, items, chunk, args.pipelined_workers)
        rounds = [summarize_run(run_pipelined(executor, items, chunk, args.pipelined_workers))
                  for _ in range(args.rounds)]
        record["configs"][f"P{args.pipelined_workers}x{chunk}"] = {
            "rounds": rounds, "summary": median_summary(rounds)}
        path = out_dir / f"pipelined-{args.pipelined_workers}x{chunk}.json"
        path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        print_table(record)
        print(f"\n结果已写入 {path}")
        return 0

    modes = {m.strip().upper() for m in args.modes.split(",") if m.strip()}
    batches = [int(b) for b in args.batches.split(",") if b.strip()]

    # 预热一次，避免首次模型/缓存成本计入第一个配置
    if args.warmup:
        print("全局预热（A）")
        run_once("A", executor, None, items)

    configs = {}
    if "A" in modes:
        runs = []
        for i in range(args.warmup):
            print(f"A 预热 {i + 1}/{args.warmup}")
            run_once("A", executor, None, items)
        for r in range(args.rounds):
            print(f"A 第 {r + 1}/{args.rounds} 轮")
            runs.append(run_once("A", executor, None, items))
        configs["A"] = runs

    for batch in batches:
        policy_b, policy_c = make_policies(args, batch)
        for prefix, policy in (("B", policy_b), ("C", policy_c)):
            if prefix not in modes:
                continue
            name = f"{prefix}{batch}"
            runs = []
            for i in range(args.warmup):
                print(f"{name} 预热 {i + 1}/{args.warmup}")
                run_once(prefix, executor, policy, items)
            for r in range(args.rounds):
                print(f"{name} 第 {r + 1}/{args.rounds} 轮")
                runs.append(run_once(prefix, executor, policy, items))
            configs[name] = runs

    results = {
        "meta": {
            "executor": args.executor,
            "model": args.model if args.executor == "vllm" else "fake",
            "num": args.num,
            "rounds": args.rounds,
            "batches": batches,
            "scenario": args.scenario,
            "max_input_tokens": args.max_input_tokens,
            "bounds": args.bounds,
            "max_total_tokens": args.max_total_tokens,
            "max_wait_ms": args.max_wait_ms,
            "enforce_eager": args.enforce_eager,
        },
        "configs": {},
        "noise": [],
    }

    baseline = configs.get("A", [])
    for name, runs in configs.items():
        summaries = [summarize_run(run) for run in runs]
        entry = {
            "rounds": summaries,
            "summary": median_summary(summaries),
        }
        comparisons = []
        for i, run in enumerate(runs):
            if name != "A" and i < len(baseline):
                comparisons.append(base.compare_with_baseline(
                    baseline[i]["vectors"], run["vectors"]))
            elif name == "A" and i > 0:
                comparisons.append(base.compare_with_baseline(
                    baseline[0]["vectors"], run["vectors"]))
        entry["vs_a_rounds"] = comparisons
        if comparisons:
            entry["vs_a"] = median_comparison(comparisons)
        results["configs"][name] = entry

    for i in range(1, min(len(baseline), 3)):
        results["noise"].append(base.compare_with_baseline(
            baseline[0]["vectors"], baseline[i]["vectors"]))

    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = out_dir / f"matrix-{args.executor}-n{args.num}-{stamp}.json"
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print_table(results)
    print(f"\n结果已写入 {path}")
    return 0


def median_comparison(comparisons: list[dict]) -> dict:
    return {
        "max_abs_diff": statistics.median(c["max_abs_diff"] for c in comparisons),
        "min_cosine": statistics.median(c["min_cosine"] for c in comparisons),
        "matched": min(c["matched"] for c in comparisons),
    }


if __name__ == "__main__":
    raise SystemExit(main())
