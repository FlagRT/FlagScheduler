#!/usr/bin/env python3
"""昇腾 NPU 上的组批 / 长度分桶基准核对（A/B/C）。

A = 一次直连；B = 按 batch 档位封口不分组；C = 同档位 + 长度分桶。跑
`benchmarks/bench_matrix_compare.py`（`--executor vllm`，真实引擎）拿结果，再判定：

- 分桶 C 相对直连 A 的 p50 是否显著下降（默认 ≥30%）
- A 自身跨轮是否一致（同组成重复调用的 max_abs 应为 0）——不一致说明测量不可用

吞吐变化与 padding 只作为信息记录，不参与判定：910C 的历史与实测都显示外层组批
**降低**吞吐，分桶的价值在延迟，不在这里。

三态：PASS / 0，FAIL / 1（延迟收益不达标或基线不可复现），ERROR / 2。

用法（容器内，映射一张空闲 davinci 卡，`unset VLLM_PLUGINS`）：
    python scripts/npu_batching_check.py --model /models/Qwen3-Embedding-0.6B \
        --out-dir /work/.tmp/bench-npu --output /work/.tmp/batching.json
    # 复用已有结果，不重跑引擎：
    python scripts/npu_batching_check.py --reuse /path/to/matrix-*.json
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import glob
import json
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MIN_P50_GAIN = 0.30


def repo_anchor() -> dict:
    def git(*args):
        try:
            return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True,
                                  text=True, timeout=15).stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            return None
    return {"path": str(ROOT), "commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain"))}


def run_benchmark(args) -> Path:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-B", "benchmarks/bench_matrix_compare.py",
               "--executor", "vllm", "--model", args.model, "--num", str(args.num),
               "--rounds", str(args.rounds), "--batches", args.batches,
               "--max-input-tokens", str(args.max_input_tokens),
               "--max-total-tokens", str(args.max_total_tokens),
               "--enforce-eager", "--out-dir", str(out_dir)]
    log = out_dir / "bench.log"
    with log.open("w", encoding="utf-8") as sink:
        completed = subprocess.run(command, cwd=str(ROOT), stdout=sink,
                                   stderr=subprocess.STDOUT, timeout=args.timeout)
    if completed.returncode:
        raise RuntimeError(f"benchmark exited with {completed.returncode}; see {log}")
    produced = sorted(glob.glob(str(out_dir / "matrix-*.json")))
    if not produced:
        raise RuntimeError(f"benchmark produced no matrix-*.json in {out_dir}")
    return Path(produced[-1])


def load_matrix(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "configs" not in data and "results" not in data:
        # 兼容两种字段命名：直接给 results 列表时按 config 建索引
        raise RuntimeError(f"unexpected benchmark output shape: {sorted(data)[:8]}")
    return data


def summary(data: dict) -> dict:
    """把 bench 输出整理成 {config: {req_per_s, p50_ms, p95_ms, padding, batches}}。

    bench_matrix_compare.py 的输出结构：``configs`` 是 {配置名: {summary, rounds, vs_a}}，
    每项的中位数在 ``summary`` 里（字段 requests_per_s / e2e_p50_ms / padding_avg / batches）。
    也兼容旧式 ``results`` 列表。
    """
    configs = data.get("configs")
    by_config = {}
    if isinstance(configs, dict):
        for name, entry in configs.items():
            block = entry.get("summary") if isinstance(entry, dict) else None
            if not isinstance(block, dict):
                continue
            by_config[name] = {
                "req_per_s": block.get("requests_per_s"),
                "p50_ms": block.get("e2e_p50_ms"),
                "p95_ms": block.get("e2e_p95_ms"),
                "padding": block.get("padding_avg"),
                "batches": block.get("batches"),
            }
    elif isinstance(configs, list):
        for entry in configs:
            name = entry.get("config") or entry.get("name")
            if name:
                by_config[name] = {
                    "req_per_s": entry.get("throughput_req_s") or entry.get("req_per_s"),
                    "p50_ms": entry.get("e2e_p50_ms") or entry.get("p50_ms"),
                    "p95_ms": entry.get("e2e_p95_ms") or entry.get("p95_ms"),
                    "padding": entry.get("padding_ratio"),
                    "batches": entry.get("batch_count") or entry.get("batches"),
                }
    if not by_config:
        raise RuntimeError(f"no per-config results in {sorted(data)[:8]}")
    return by_config


def judge(stats: dict, noise: dict | list) -> tuple[bool, list[dict], dict]:
    checks = []

    def add(name, ok, detail):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    add("基线 A 存在且可测", "A" in stats and stats["A"]["p50_ms"], stats.get("A"))
    # noise：bench 输出的 list，每项是某一轮相对 A 的 max_abs_diff / min_cosine。
    worst = 0.0
    if isinstance(noise, list):
        worst = max((item.get("max_abs_diff", 0.0) for item in noise if isinstance(item, dict)),
                    default=0.0)
    elif isinstance(noise, dict):
        worst = noise.get("max_abs", 0.0)
    add("A 自身跨轮一致（同组成重复调用 max_abs=0）", worst == 0.0, {"max_abs": worst, "noise": noise})

    baseline = (stats.get("A") or {}).get("p50_ms")
    gains = {}
    for name, entry in sorted(stats.items()):
        if name.startswith("C") and baseline and entry.get("p50_ms"):
            gains[name] = 1 - entry["p50_ms"] / baseline
    add(f"分桶相对直连的 p50 降幅 ≥ {MIN_P50_GAIN:.0%}",
        bool(gains) and max(gains.values()) >= MIN_P50_GAIN,
        {name: round(gain, 3) for name, gain in gains.items()})

    info = {"baseline_p50_ms": baseline,
            "p50_gain_vs_A": {name: round(gain, 3) for name, gain in gains.items()},
            "throughput_vs_A": {name: round((entry["req_per_s"] or 0) / stats["A"]["req_per_s"] - 1, 3)
                                for name, entry in sorted(stats.items())
                                if name != "A" and entry.get("req_per_s")},
            "not_judged": "吞吐与 padding 仅记录：外层组批在 910C 上预期降低吞吐，价值在延迟"}
    return all(check["pass"] for check in checks), checks, info


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="A/B/C batching and bucketing check on Ascend NPU")
    parser.add_argument("--model", default="/models/Qwen3-Embedding-0.6B")
    parser.add_argument("--num", type=int, default=192)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--batches", default="32,64,128")
    parser.add_argument("--max-input-tokens", type=int, default=2048)
    parser.add_argument("--max-total-tokens", type=int, default=32768)
    parser.add_argument("--out-dir", default="/work/.tmp/bench-npu")
    parser.add_argument("--reuse", help="reuse an existing matrix-*.json instead of running")
    parser.add_argument("--timeout", type=int, default=3000)
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    report = {"schema": "flagscheduler.npu-batching-check/v1", "kind": "real-engine",
              "executed_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
              "python": platform.python_version(), "repo": repo_anchor(),
              "params": {"model": args.model, "num": args.num, "rounds": args.rounds,
                         "batches": args.batches, "max_input_tokens": args.max_input_tokens,
                         "max_total_tokens": args.max_total_tokens}}
    try:
        matrix_path = Path(args.reuse) if args.reuse else run_benchmark(args)
        report["matrix"] = str(matrix_path)
        data = load_matrix(matrix_path)
        stats = summary(data)
        noise = data.get("noise") or data.get("platform_noise") or []
        report["noise"] = noise
        report["configs"] = stats
        passed, checks, info = judge(stats, noise)
        report["checks"] = checks
        report["info"] = info
    except Exception as exc:  # noqa: BLE001
        report["error"] = {"type": type(exc).__name__, "message": str(exc)[:2000]}
        if args.output:
            _write(args.output, report)
        print(f"overall: ERROR — 无法下判定: {type(exc).__name__}: {str(exc)[:400]}")
        return 2
    if args.output:
        _write(args.output, report)
    print(f"{'config':<8}{'req/s':>9}{'p50 ms':>10}{'p95 ms':>10}{'padding':>9}")
    for name, entry in sorted(stats.items()):
        print(f"{name:<8}{entry['req_per_s'] or 0:>9.1f}{entry['p50_ms'] or 0:>10.1f}"
              f"{entry['p95_ms'] or 0:>10.1f}{entry['padding'] if entry['padding'] is not None else -1:>9.3f}")
    print("p50 gain vs A:", report["info"]["p50_gain_vs_A"])
    print("throughput vs A:", report["info"]["throughput_vs_A"])
    failed = [check for check in report["checks"] if not check["pass"]]
    for check in failed:
        print(f"[FAIL] {check['check']}: {json.dumps(check['detail'], ensure_ascii=False)[:300]}")
    print(f"{len(report['checks']) - len(failed)}/{len(report['checks'])} checks passed")
    if failed:
        print("overall: FAIL — 分桶收益不达标或基线不可复现")
        return 1
    print("overall: PASS — 分桶显著降低 p50，基线跨轮一致（吞吐变化仅记录）")
    return 0


def _write(path: str, report: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
                          encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
