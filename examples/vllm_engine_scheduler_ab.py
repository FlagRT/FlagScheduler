"""真机验收：同一组并发候选，原生 vs FlagScheduler 引擎调度器（真实 vLLM 引擎）。

与 ``flagscheduler.integrations.engine_scheduler_check``（无设备、只驱动调度器类）不同，
这里在真实引擎上走完整链路：FlagScheduler 的 vllm-engine 后端把候选逐个交给
AsyncLLM，``scheduler_cls`` 在 vLLM 引擎核心子进程里生效，选中记录从该子进程写回。
本脚本不起 HTTP 服务，只回答"引擎实际选中了谁、按什么顺序"，并确认两臂都正确完成
了全部请求。

两个臂使用同一组输入、同一到达顺序、同一引擎参数，只有调度器类不同：
  control  FlagNativeScheduler：原生决策（取队头）+ 选中记录
  policy   FlagScheduler：同优先级候选中剩余 prefill token 最少者优先

前置条件（基线之外，需自行确认）：
  - 一张空闲的加速卡；宿主侧先过设备纪律闸门：python scripts/npu_device_gate.py
  - 本地 Qwen3-Embedding 权重目录，以及受支持版本的 vLLM（见 --expect-version）

判定（取自引擎核心写回的选中记录，不是外层队列顺序或响应顺序）：
  overall: PASS / 0   两臂全部请求完成且向量有限；对照臂按到达序被选中；自定义臂
                      在同优先级内按剩余 token 非降序且与对照不同；每步不超 token 预算
  overall: FAIL / 1   引擎的选中行为不符合判据，或有请求未完成
  overall: ERROR / 2  无法下判定（引擎起不来、权重缺失、版本不支持等）

用法：
    python examples/vllm_engine_scheduler_ab.py --model /models/Qwen3-Embedding-0.6B \\
        --expect-version 0.20.2+empty --output evidence.json

两臂同一文本的向量一致性只作为信息记录，不参与判定（部分平台在 pooling 上有
跨调用数值漂移，映射正确性与数值一致性应分别验收）。
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CONTROL = "flagscheduler.integrations.vllm_scheduler.FlagNativeScheduler"
POLICY = "flagscheduler.integrations.vllm_scheduler.FlagScheduler"
# 按到达顺序给出的候选 token 数：r0 最长且最先到达，预算放不下全部。
LENGTHS = (300, 20, 120, 60, 240, 40, 180, 80)
MODEL = "Qwen/Qwen3-Embedding-0.6B"
# 混合优先级模式：故意让最长、最先到达的 r0 是低优先级，让它排在几个短的
# 高优先级请求之后。FlagScheduler 的优先级越大越先；交给 vLLM 时取负。
PRIORITIES = {"r0": -1, "r1": 3, "r2": 0, "r3": 3, "r4": -1, "r5": 0, "r6": 3, "r7": 0}


def candidates(priorities: dict[str, int] | None = None) -> list[tuple[str, str, int]]:
    """返回 (request_id, text, priority)。priorities 为空时全部同优先级（0）。"""
    return [(f"r{index}", " ".join(["片段"] * tokens),
             (priorities or {}).get(f"r{index}", 0)) for index, tokens in enumerate(LENGTHS)]


def _node_config(model, candidates_count, *, expect_version, scheduler_class, trace_dir,
                 token_budget, max_num_seqs, max_model_len, gpu_memory_utilization,
                 scheduling_policy=None) -> dict:
    return {
        "schema_version": 1, "max_pending": candidates_count, "result_history": candidates_count,
        "bindings": [{
            "id": "embedding", "model": MODEL, "backend": "vllm-engine",
            "options": {
                "model_path": model, "max_inflight": candidates_count,
                "expect_version": expect_version, "trace_dir": str(trace_dir),
                "llm_options": {"scheduler_cls": scheduler_class, "max_num_seqs": max_num_seqs,
                                "max_num_batched_tokens": token_budget, "max_model_len": max_model_len,
                                "enable_prefix_caching": False, "enforce_eager": True,
                                "gpu_memory_utilization": gpu_memory_utilization,
                                # 混合优先级必须让引擎按优先级建队列（vLLM 的 priority 策略）；
                                # 默认 fcfs 下引擎按到达序，跨优先级语义不存在。
                                **({"scheduling_policy": scheduling_policy}
                                   if scheduling_policy else {})}},
            # 外层不做合批等待：候选一到就交给引擎，由引擎决定先执行谁。
            "policy": {"policy_version": "engine-ab", "bucket_upper_bounds": [max_model_len],
                       "max_batch_size": candidates_count,
                       "max_total_tokens": candidates_count * max_model_len, "max_wait_ms": 0.0}}]}


async def run_arm(model, items, *, expect_version, scheduler_class, trace_dir,
                  scheduling_policy=None, **engine) -> dict:
    """用一个真实引擎跑完一臂：全部候选一次交给引擎，收集引擎写回的选中记录。

    items 是 (request_id, text, priority) 三元组；优先级经 Request.priority 进入
    组批器，并由 vllm-engine 后端取负后透传给引擎。
    """
    from flagscheduler.config import parse_config
    from flagscheduler.contracts import Request
    from flagscheduler.runtime import NodeRuntime

    config = parse_config(_node_config(model, len(items), expect_version=expect_version,
                                       scheduler_class=scheduler_class, trace_dir=trace_dir,
                                       scheduling_policy=scheduling_policy, **engine))
    node = NodeRuntime(config)  # 加载模型并启动引擎（阻塞）
    try:
        await node.start()
        backend = node.backends["embedding"]
        lengths = {rid: backend.count_cost(text) for rid, text, _ in items}
        started = time.monotonic()
        records = await asyncio.gather(*[node.submit(Request(rid, "embedding", text, priority=priority))
                                         for rid, text, priority in items])
        # 调度器在执行一步之前就写下了该步的选中记录，但节点循环是周期性读取的：
        # 最后一步的记录可能晚于结果到达。读结论之前先把记录读完。
        backend.drain_engine_events()
        return {
            "scheduler_class": scheduler_class, "scheduler_info": backend.scheduler_info,
            "device": backend.device_info, "token_lengths": lengths,
            "priorities": {rid: priority for rid, _, priority in items},
            "selection": backend.engine_selection(),
            "records": {record["request_id"]: {key: record.get(key) for key in
                                               ("status", "queue_ms", "execution_ms", "elapsed_ms", "detail", "error")}
                        for record in records},
            "vectors": {record["request_id"]: record["output"] for record in records
                        if record["status"] == "completed"},
            "wall_ms": (time.monotonic() - started) * 1000}
    finally:
        await node.stop()  # 排空并关闭引擎，释放设备给下一臂


def _orders(arm: dict) -> list[list[str]]:
    return [[item["request_id"] for item in step["admitted"]] for step in arm["selection"]]


def compare(control: dict, policy: dict, token_budget: int) -> tuple[bool, list[dict], dict]:
    """逐条判据；返回（是否全部通过，判据列表，说明性信息）。"""
    checks = []

    def add(name, ok, detail):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    arrival = [rid for rid, _ in sorted(control["token_lengths"].items(),
                                        key=lambda item: int(item[0][1:]))]
    lengths = control["token_lengths"]
    for arm in (control, policy):
        tag = arm["scheduler_class"].rsplit(".", 1)[-1]
        statuses = {rid: record["status"] for rid, record in arm["records"].items()}
        add(f"[{tag}] 全部候选完成", list(statuses) == arrival and set(statuses.values()) == {"completed"},
            statuses)
        dims = sorted({len(vector) for vector in arm["vectors"].values()})
        finite = all(isinstance(value, (int, float)) and math.isfinite(value)
                     for vector in arm["vectors"].values() for value in vector)
        add(f"[{tag}] 向量维度一致且全部为有限数",
            len(dims) == 1 and dims[0] > 0 and finite, {"dims": dims, "requests": len(arm["vectors"])})
        steps = [step["admitted"] for step in arm["selection"]]
        selected = [item["request_id"] for step in steps for item in step]
        add(f"[{tag}] 引擎核心为每个候选写回一次选中记录",
            sorted(selected) == sorted(arrival), {"steps": len(steps), "request_ids": selected})
        add(f"[{tag}] 每步不超过 token 预算",
            all(sum(item.get("new_tokens") or 0 for item in step) <= token_budget for step in steps),
            [sum(item.get("new_tokens") or 0 for item in step) for step in steps])
    control_order = [rid for step in _orders(control) for rid in step]
    policy_steps = _orders(policy)
    priorities = control["priorities"]
    mixed = len(set(priorities.values())) > 1

    def nondecreasing_key(step, key):
        return all(key(a) <= key(b) for a, b in zip(step, step[1:]))

    if mixed:
        # 混合优先级：vLLM 的 priority 策略（数值越小越先）决定同一调度步内的顺序。
        # 判据只做在**步内**：跨步的顺序由 token 预算和到达时刻决定，不是调度器能控的
        # （实测第 1 步只有先到的 r6 可调度，第 2 步才拿到其余 7 条）。拿整条拼接序列
        # 要求"优先级非降"会误判。
        engine_rank = {rid: -priorities[rid] for rid in priorities}   # vLLM：越小越先
        for arm in (control, policy):
            tag = arm["scheduler_class"].rsplit(".", 1)[-1]
            steps = _orders(arm)
            violations = [(step, a, b) for step in steps for a, b in zip(step, step[1:])
                          if engine_rank[a] > engine_rank[b]]
            add(f"[{tag}] 同一调度步内优先级非降（低优先级不越过更高优先级）",
                not violations, {"violations": violations,
                                 "steps": [[(rid, priorities[rid]) for rid in step] for step in steps]})
        # 同优先级内：自定义臂按剩余 token 非降序（对照臂按到达序）。
        def within_priority_ok(steps):
            for step in steps:
                for a, b in zip(step, step[1:]):
                    if priorities[a] == priorities[b] and lengths[a] > lengths[b]:
                        return False
            return True
        add("[policy] 同优先级内按剩余 token 非降序", within_priority_ok(policy_steps), policy_steps)
        add("[policy] 选中顺序与对照不同",
            [rid for step in policy_steps for rid in step] != control_order, policy_steps)
    else:
        add("[control] 引擎按到达序选中（原生决策）", control_order == arrival, control_order)
        add("[policy] 同优先级内按剩余 token 非降序",
            all(a in lengths and b in lengths and lengths[a] <= lengths[b]
                for step in policy_steps for a, b in zip(step, step[1:])),
            policy_steps)
        add("[policy] 选中顺序与对照不同",
            [rid for step in policy_steps for rid in step] != control_order, policy_steps)

    # 说明性信息：不参与判定。
    agreement = []
    for rid, left in control["vectors"].items():
        right = policy["vectors"].get(rid)
        if right and len(left) == len(right) and all(
                isinstance(value, (int, float)) for vector in (left, right) for value in vector):
            dot = sum(a * b for a, b in zip(left, right))
            norm = math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))
            if norm:
                agreement.append(dot / norm)
    info = {"min_cosine_across_arms": min(agreement) if agreement else None,
            "compared_requests": len(agreement),
            "wall_ms": {arm["scheduler_class"].rsplit(".", 1)[-1]: round(arm["wall_ms"], 1)
                        for arm in (control, policy)},
            "token_lengths": lengths, "priorities": priorities}
    return all(check["pass"] for check in checks), checks, info


def _digest(vectors: dict) -> dict[str, str]:
    return {rid: hashlib.sha256(json.dumps(vector).encode()).hexdigest()[:16]
            for rid, vector in vectors.items()}


def _repo_anchor() -> dict:
    def git(*args):
        try:
            return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True,
                                  text=True, timeout=15).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    return {"path": str(ROOT), "commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain"))}


def _versions() -> dict:
    from importlib import metadata
    versions = {}
    for name in ("vllm", "vllm-ascend", "torch"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Real-engine native-vs-FlagScheduler scheduler "
                                                 "comparison through the vllm-engine backend")
    parser.add_argument("--model", required=True, help="local Qwen3-Embedding weights directory")
    parser.add_argument("--expect-version", required=True,
                        help="exact vLLM distribution version of this environment "
                             "(e.g. 0.20.2+empty on the 910C image, 0.21.0 elsewhere)")
    parser.add_argument("--output", help="write the evidence JSON here")
    parser.add_argument("--token-budget", type=int, default=512, help="max_num_batched_tokens")
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--max-model-len", type=int, default=1024)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument("--mixed-priority", action="store_true",
                        help="给候选赋不同优先级（见 PRIORITIES），验证跨优先级与同优先级内的选择顺序")
    args = parser.parse_args(argv)
    report = {"schema": "flagscheduler.engine-ab/v1", "kind": "real-engine",
              "executed_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
              "repo": _repo_anchor(), "python": platform.python_version(),
              "model": {"path": args.model,
                        "config_sha256": hashlib.sha256((Path(args.model) / "config.json").read_bytes()).hexdigest()
                        if (Path(args.model) / "config.json").is_file() else None},
              "engine": {key: getattr(args, key) for key in
                         ("token_budget", "max_num_seqs", "max_model_len", "gpu_memory_utilization")},
              "candidates": [{"request_id": rid, "words": len(text.split()), "priority": priority}
                             for rid, text, priority in
                             candidates(PRIORITIES if args.mixed_priority else None)]}
    try:
        report["versions"] = _versions()
        items = candidates(PRIORITIES if args.mixed_priority else None)
        work = Path(tempfile.mkdtemp(prefix="flagscheduler-engine-ab-"))
        engine = {"token_budget": args.token_budget, "max_num_seqs": args.max_num_seqs,
                  "max_model_len": args.max_model_len,
                  "gpu_memory_utilization": args.gpu_memory_utilization}
        # 混合优先级模式下显式启用引擎的 priority 策略；否则 FCFS 队列不看优先级。
        policy_mode = "priority" if args.mixed_priority else None
        control = asyncio.run(run_arm(args.model, items, expect_version=args.expect_version,
                                      scheduler_class=CONTROL, trace_dir=work / "control",
                                      scheduling_policy=policy_mode, **engine))
        policy = asyncio.run(run_arm(args.model, items, expect_version=args.expect_version,
                                     scheduler_class=POLICY, trace_dir=work / "policy",
                                     scheduling_policy=policy_mode, **engine))
        passed, checks, info = compare(control, policy, args.token_budget)
        for arm in (control, policy):
            arm["vector_sha256"] = _digest(arm.pop("vectors"))  # 证据里只留摘要，不留向量本体
        report.update(control=control, policy=policy, info=info, checks=checks)
    except Exception as exc:  # noqa: BLE001 - 任何无法完成判定的异常都归 ERROR
        report["error"] = {"type": type(exc).__name__, "message": str(exc)[:2000]}
        if args.output:
            Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
                                         encoding="utf-8")
        print(f"overall: ERROR — 无法下判定: {type(exc).__name__}: {str(exc)[:400]}")
        return 2
    print(f"[control] engine selected: {_orders(control)}")
    print(f"[policy ] engine selected: {_orders(policy)}")
    for check in checks:
        if not check["pass"]:
            print(f"[FAIL] {check['check']}: {json.dumps(check['detail'], ensure_ascii=False)[:600]}")
    print(f"token lengths: {info['token_lengths']}")
    print(f"min cosine across arms: {info['min_cosine_across_arms']} (informational, not judged)")
    if args.output:
        Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
                                     encoding="utf-8")
    failed = [check for check in checks if not check["pass"]]
    print(f"{len(checks) - len(failed)}/{len(checks)} checks passed")
    if failed:
        print("overall: FAIL — 引擎的选中行为不符合判据")
        return 1
    print("overall: PASS — 引擎实际选中的请求与顺序随调度器改变；原生约束保持")
    return 0


if __name__ == "__main__":
    sys.exit(main())
