"""引擎内部调度验收（离线）：同一组并发候选，原生 vs FlagScheduler 调度器。

在没有加速卡的进程里，用**已安装 vLLM 的真实 Scheduler 类**跑原生调度代码，
比较三个臂在同一组候选上、每个调度步实际选中的请求：

  native   vLLM 原生类，不做任何改动（参照）
  control  FlagNativeScheduler：原生决策 + 选中记录（证明记录本身不改变决策）
  policy   FlagScheduler：自定义决策（同优先级候选中剩余 prefill 最少者优先）

它验证的是调度算法与适配器，**不是真机**：不加载模型权重（只用一份合成的最小
config.json）、不触碰设备、不产出向量。真机上的引擎行为——AsyncLLM 候选提交、
EngineCore 子进程里的 scheduler_cls 解析、设备执行——必须另行验收。

判定取自原生 ``Scheduler.schedule()`` 的返回值（``scheduled_new_reqs``），即引擎
真实做出的选择；外层队列顺序与响应顺序都不作为证据。

三态自判定：overall: PASS / 0，FAIL / 1，ERROR / 2。用法：
    python -m flagscheduler.integrations.engine_scheduler_check [--output evidence.json]
"""
from __future__ import annotations

import argparse
from importlib import metadata
from dataclasses import fields as dataclass_fields
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

from .scheduler_trace import TRACE_ENV, read_trace
from .versions import check_version, installed_version

# 同一组并发候选：按到达顺序给 8 条长短混合的请求，token 预算放不下全部，
# 引擎每一步必须做选择。r0 最长且最先到达。
CANDIDATES = (("r0", 300), ("r1", 20), ("r2", 120), ("r3", 60),
              ("r4", 240), ("r5", 40), ("r6", 180), ("r7", 80))
TOKEN_BUDGET = 512
MAX_NUM_SEQS = 8
BLOCK_SIZE = 16

# Qwen3-Embedding-0.6B 的 config.json 结构（不含权重）：仅用于构造 ModelConfig，
# 让调度器按池化负载的配置走原生校验路径。
SYNTHETIC_CONFIG = {
    "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
    "hidden_size": 1024, "intermediate_size": 3072, "num_hidden_layers": 28,
    "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128,
    "hidden_act": "silu", "max_position_embeddings": 32768, "max_window_layers": 28,
    "rms_norm_eps": 1e-06, "rope_theta": 1000000, "sliding_window": None,
    "tie_word_embeddings": True, "torch_dtype": "bfloat16", "use_cache": True,
    "use_sliding_window": False, "vocab_size": 151669,
    "bos_token_id": 151643, "eos_token_id": 151643,
}

_CACHE_KEYS = ("TMPDIR", "XDG_CACHE_HOME", "HF_HOME", "VLLM_CACHE_ROOT",
               "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR")


def prepare_offline_environment() -> dict:
    """让本进程能在没有设备的机器上导入 vLLM；返回本次实际设置的环境变量。

    必须在首次 import vLLM 之前调用。只做 setdefault，不覆盖调用方显式给出的值。
    """
    from ..deployment import plugin_environment
    applied = {}
    for key, value in plugin_environment().items():
        if key in _CACHE_KEYS and key not in os.environ:
            os.environ[key] = value
            applied[key] = value
    # The PPU build needs its platform plugin even for scheduler-only imports.
    # Otherwise vLLM selects upstream CUDA extensions absent from this image.
    plugins = ""
    try:
        if ".ppu" in metadata.version("torch") and metadata.version("vllm-plugin-fl"):
            plugins = "fl"
    except metadata.PackageNotFoundError:
        pass
    for key, value in (("VLLM_PLUGINS", plugins), ("TORCH_DEVICE_BACKEND_AUTOLOAD", "0"),
                       ("HF_HUB_OFFLINE", "1"), ("TRANSFORMERS_OFFLINE", "1")):
        if key not in os.environ:
            os.environ[key] = value
            applied[key] = value
    # torch 计算缓存目录时要 getpass.getuser()；无 passwd 条件的 uid 需要这几个变量之一。
    if not any(os.environ.get(key) for key in ("LOGNAME", "USER", "LNAME", "USERNAME")):
        os.environ["LOGNAME"] = value = f"uid{os.getuid()}"
        applied["LOGNAME"] = value
    return applied


def write_synthetic_model(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(SYNTHETIC_CONFIG), encoding="utf-8")
    return directory


def build_scheduler(scheduler_cls, model_dir, *, token_budget=TOKEN_BUDGET,
                    max_num_seqs=MAX_NUM_SEQS, num_blocks=10000, policy="fcfs",
                    async_scheduling=False, chunked_prefill=False):
    """用已安装 vLLM 的真实配置类离线构造一个调度器（CPU，无设备）。"""
    import torch
    from vllm.config import (CacheConfig, DeviceConfig, ModelConfig, ParallelConfig,
                             SchedulerConfig, VllmConfig)
    from vllm.v1.kv_cache_interface import (FullAttentionSpec, KVCacheConfig,
                                            KVCacheGroupSpec)
    from vllm.v1.structured_output import StructuredOutputManager

    names = {field.name for field in dataclass_fields(ModelConfig)}
    if "task" in names:  # 提供 task 入口参数的构建
        pooling = {"task": "embed"}
    elif "runner" in names:  # 上游 0.20.2 / 0.21.0：runner="pooling"
        pooling = {"runner": "pooling"}
    else:
        raise RuntimeError("this vLLM build exposes neither 'task' nor 'runner' on ModelConfig")
    model_config = ModelConfig(model=str(model_dir), trust_remote_code=False, dtype="float32",
                               seed=42, skip_tokenizer_init=True, **pooling)
    if model_config.runner_type != "pooling":
        raise RuntimeError(f"expected a pooling runner, got {model_config.runner_type!r}")
    scheduler_config = SchedulerConfig(
        max_num_seqs=max_num_seqs, max_num_batched_tokens=token_budget,
        max_model_len=token_budget, enable_chunked_prefill=chunked_prefill,
        async_scheduling=async_scheduling, policy=policy,
        is_encoder_decoder=model_config.is_encoder_decoder)
    cache_config = CacheConfig(block_size=BLOCK_SIZE, gpu_memory_utilization=0.9,
                               cache_dtype="auto", enable_prefix_caching=False)
    vllm_config = VllmConfig(scheduler_config=scheduler_config, model_config=model_config,
                             cache_config=cache_config, parallel_config=ParallelConfig(),
                             device_config=DeviceConfig(device="cpu"))
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=[KVCacheGroupSpec(
            ["layer"], FullAttentionSpec(block_size=BLOCK_SIZE, num_kv_heads=1, head_size=1,
                                         dtype=torch.float32))])
    cache_config.num_gpu_blocks = num_blocks
    return scheduler_cls(vllm_config=vllm_config, kv_cache_config=kv_cache_config,
                         block_size=BLOCK_SIZE, log_stats=False,
                         structured_output_manager=StructuredOutputManager(vllm_config))


def drive(scheduler, candidates=CANDIDATES, priorities=None, max_steps=16) -> list[dict]:
    """把同一组候选交给调度器，逐步调用原生 schedule()，记录每步引擎实际选中的请求。

    每步之后把该步选中的请求标记为完成，让下一步继续在剩余候选上做选择。
    """
    from vllm import PoolingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.request import Request, RequestStatus

    init_none_hash(sha256)
    block_hasher = get_request_block_hasher(scheduler.block_size, sha256)
    priorities = priorities or {}
    for request_id, tokens in candidates:
        scheduler.add_request(Request(
            request_id=request_id, prompt_token_ids=[1000 + i for i in range(tokens)],
            sampling_params=None, pooling_params=PoolingParams(),
            block_hasher=block_hasher, priority=priorities.get(request_id, 0)))
    steps = []
    for _ in range(max_steps):
        output = scheduler.schedule()
        admitted = [data.req_id for data in output.scheduled_new_reqs]
        steps.append({"admitted": admitted,
                      "tokens": output.total_num_scheduled_tokens,
                      "running": len(scheduler.running)})
        if not admitted:
            break
        scheduler.finish_requests(admitted, RequestStatus.FINISHED_STOPPED)
    scheduler.shutdown()
    return steps


def _admitted(steps) -> list[list[str]]:
    return [step["admitted"] for step in steps if step["admitted"]]


def _three_arms(model_dir, work_dir, name, classes, priorities, trace_path, **limits):
    """同一组候选依次交给三个臂；只有自定义臂写选中记录。"""
    outcome, trace = {}, None
    for arm, cls in (("native", classes[0]), ("control", classes[1]), ("policy", classes[2])):
        if arm == "policy":
            trace_path.unlink(missing_ok=True)
            os.environ[TRACE_ENV] = str(trace_path)
        else:
            os.environ.pop(TRACE_ENV, None)
        scheduler = build_scheduler(cls, model_dir, **limits)
        outcome[arm] = drive(scheduler, priorities=priorities)
    os.environ.pop(TRACE_ENV, None)
    events, _ = read_trace(trace_path)
    trace = [[item["request_id"] for item in event["admitted"]] for event in events]
    return {"scenario": name, "priorities": priorities, "limits": limits,
            "native": _admitted(outcome["native"]), "control": _admitted(outcome["control"]),
            "policy_arm": _admitted(outcome["policy"]), "trace": trace,
            "usage": {arm: [(s["tokens"], s["running"]) for s in steps]
                      for arm, steps in outcome.items()}}


def run(model_dir: Path, work_dir: Path) -> dict:
    """执行三臂对照；返回报告。无法构造/运行时抛异常，由 main() 归为 ERROR。"""
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.platforms import current_platform

    from .vllm_scheduler import (FlagAsyncScheduler, FlagNativeAsyncScheduler,
                                 FlagNativeScheduler, FlagScheduler)

    scenarios = []
    for chunked in (False, True):
        for mode, classes in (("sync", (Scheduler, FlagNativeScheduler, FlagScheduler)),
                              ("async", (AsyncScheduler, FlagNativeAsyncScheduler,
                                         FlagAsyncScheduler))):
            for policy, priorities in (("fcfs", {}), ("priority", {"r0": -5})):
                scenarios.append(_three_arms(
                    model_dir, work_dir, f"{mode}/{policy}/chunked={chunked}", classes,
                    priorities, work_dir / f"trace-{mode}-{policy}-c{int(chunked)}.jsonl",
                    policy=policy, async_scheduling=(mode == "async"), chunked_prefill=chunked))
    # KV 极小：只有 4 块 × 16 token。约束由原生 allocate_slots 执行，这里看各臂是否遵守。
    scenarios.append(_three_arms(
        model_dir, work_dir, "sync/fcfs/kv=4blocks",
        (Scheduler, FlagNativeScheduler, FlagScheduler), {},
        work_dir / "trace-sync-fcfs-kv.jsonl", num_blocks=4))
    return {"vllm_version": installed_version(), "vllm_public_version": check_version(),
            "platform": type(current_platform).__name__, "token_budget": TOKEN_BUDGET,
            "max_num_seqs": MAX_NUM_SEQS, "block_size": BLOCK_SIZE,
            "candidates": [{"request_id": rid, "tokens": tokens} for rid, tokens in CANDIDATES],
            "scenarios": scenarios}


def _nondecreasing_within_priority(order, priorities, key) -> bool:
    """同一优先级的相邻请求按 key 非降序；跨优先级的相邻对不作要求。"""
    return all(key[a] <= key[b] or priorities.get(a, 0) != priorities.get(b, 0)
               for a, b in zip(order, order[1:]))


def judge(report: dict) -> tuple[bool, list[dict]]:
    """逐条判据；返回（是否全部通过，判据列表）。"""
    lengths = dict(CANDIDATES)
    ids = sorted(lengths)
    checks = []

    def add(name, ok, detail):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    for scenario in report["scenarios"]:
        tag, priorities = scenario["scenario"], scenario["priorities"]
        native, control, policy = scenario["native"], scenario["control"], scenario["policy_arm"]
        # KV 受限场景里放不进 KV 的请求按设计永远不会被调度，"无丢失"不适用。
        kv_limited = scenario["limits"].get("num_blocks", 0) < 10000
        add(f"[{tag}] 对照臂与未改动的原生类逐步一致（选中记录不改变决策）",
            control == native, {"native": native, "control": control})
        add(f"[{tag}] 自定义臂的选中结果与原生不同", policy != native, {"policy": policy})
        kv_tokens = scenario["limits"].get("num_blocks", 10000) * report["block_size"]
        for arm, steps in (("native", native), ("control", control), ("policy", policy)):
            usage = scenario["usage"][arm]
            add(f"[{tag}] {arm} 臂每步不超过 token 预算、KV 容量与 max_num_seqs",
                all(tokens <= report["token_budget"] and tokens <= kv_tokens
                    and running <= report["max_num_seqs"] for tokens, running in usage),
                {"usage[tokens, running]": usage, "kv_tokens": kv_tokens})
            if not kv_limited:
                add(f"[{tag}] {arm} 臂所有候选最终都被选中（无丢失）",
                    sorted(rid for step in steps for rid in step) == ids, {"selected": steps})
        add(f"[{tag}] 自定义臂在同优先级内按剩余 token 非降序",
            all(_nondecreasing_within_priority(step, priorities, lengths) for step in policy),
            {"policy": policy})
        if priorities:
            # vLLM 的 priority 数值越小越先；相邻对非降序即没有低优先级越过更高优先级。
            add(f"[{tag}] priority 策略下不越级：每步内优先级非降序，且高优先级的 r0 首个被选",
                all(priorities.get(a, 0) <= priorities.get(b, 0)
                    for step in policy for a, b in zip(step, step[1:]))
                and policy[0][:1] == ["r0"], {"policy": policy})
        add(f"[{tag}] 选中记录与 SchedulerOutput 的选中顺序一致",
            scenario["trace"] == policy, {"trace": scenario["trace"]})
    # 同一决策在同步与异步调度模式下结果一致（决策在基类 schedule() 里）。
    for scenario in report["scenarios"]:
        if scenario["scenario"].startswith("async/"):
            twin = next(s for s in report["scenarios"]
                        if s["scenario"] == "sync/" + scenario["scenario"][len("async/"):])
            add(f"[{scenario['scenario']}] 同步与异步模式的选中结果一致",
                scenario["policy_arm"] == twin["policy_arm"], {"async": scenario["policy_arm"]})
    return all(check["pass"] for check in checks), checks


def _repo_anchor() -> dict:
    root = Path(__file__).resolve().parents[2]

    def git(*args):
        try:
            return subprocess.run(["git", "-C", str(root), *args], capture_output=True,
                                  text=True, timeout=15).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    return {"path": str(root), "commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain"))}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline native-vs-FlagScheduler engine scheduler check against the "
                    "installed vLLM (no device, no model weights)")
    parser.add_argument("--output", help="Write the evidence JSON (report + checks) here")
    args = parser.parse_args(argv)
    report = {"schema": "flagscheduler.engine-scheduler-check/v1",
              "kind": "offline-scheduler-only", "python": platform.python_version(),
              "repo": _repo_anchor()}
    try:
        report["environment"] = {"overrides": prepare_offline_environment()}
        work_dir = Path(tempfile.mkdtemp(prefix="flagscheduler-engine-check-"))
        report["environment"]["work_dir"] = str(work_dir)
        report.update(run(write_synthetic_model(work_dir / "model"), work_dir))
        passed, checks = judge(report)
        report["checks"] = checks
    except Exception as exc:  # noqa: BLE001 - 任何无法完成判定的异常都归 ERROR
        report["error"] = {"type": type(exc).__name__, "message": str(exc)[:2000]}
        if args.output:
            _write(args.output, report)
        print(f"overall: ERROR — 无法下判定: {type(exc).__name__}: {str(exc)[:400]}")
        return 2
    for scenario in report["scenarios"]:
        print(f"[scenario {scenario['scenario']}] native={scenario['native']}")
        print(f"[scenario {scenario['scenario']}] policy={scenario['policy_arm']}")
    failed = [check for check in report["checks"] if not check["pass"]]
    for check in failed:
        print(f"[FAIL] {check['check']}: "
              f"{json.dumps(check['detail'], ensure_ascii=False)[:600]}")
    if args.output:
        _write(args.output, report)
    print(f"vLLM {report['vllm_version']} | platform {report['platform']} | "
          f"{len(report['checks']) - len(failed)}/{len(report['checks'])} checks passed")
    if failed:
        print("overall: FAIL — 引擎调度行为不符合判据")
        return 1
    print("overall: PASS — 自定义调度器改变了引擎实际选中的请求；原生约束保持；"
          "对照臂与原生一致")
    return 0


def _write(path, report) -> None:
    Path(path).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
