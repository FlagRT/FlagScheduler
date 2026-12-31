#!/usr/bin/env python3
"""torch-predict 平头哥 PPU 路径的真卡核对（在映射了 alixpu 设备的容器内运行）。

对三个内置参考模型比较 CPU 与 PPU 的输出：权重在 CPU 上按同一 seed 生成后再搬到
设备，所以 CPU 与 PPU 用的是同一份权重。另外经 FlagScheduler 的 NodeRuntime 把请求
从接纳、组批、执行走到完成，跑一遍真实链路。参考实现是随机初始化的，结果只用于
核对推理链路与数值一致性，不代表任何业务模型。

平头哥的 PyTorch 构建把 PPU 暴露在 torch.cuda 命名空间下；平台的设备写法是
``ppu`` / ``ppu:N``，适配器在校验可见设备和下标后返回对应的 ``cuda`` / ``cuda:N``。

判定（三态）：
  overall: PASS / 0   float32 下 PPU 与 CPU 的最大绝对差 ≤ 1e-4；同 seed 两次 PPU
                      执行的最大差 ≤ 1e-6；float16 输出有限且落在 [0, 1]；经
                      NodeRuntime 的请求全部完成，输出与 CPU 的差 ≤ 1e-4
  overall: FAIL / 1   任一判据不满足
  overall: ERROR / 2  无法下判定（容器里看不到 PPU、torch 加载失败、算子报错等）

用法（宿主侧，先确认目标卡空闲）：
    docker run --rm --device /dev/alixpu --device /dev/alixpu_ctl \
      --device /dev/alixpu_ppu<N> -v <仓库>:/work -w /work \
      -e CUDA_VISIBLE_DEVICES=0 <推理镜像> \
      python3 scripts/ppu_torch_predict_check.py --output /work/.tmp/ppu-torch-predict.json

只映射一张卡时，容器内它恒为 0 号设备（CUDA_VISIBLE_DEVICES=0）。完整日志留在容器或
--output 指向的位置，仓内只应保存 summary。
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EXAMPLE = ROOT / "examples/flagscheduler.torch.json"
FP32_TOLERANCE = 1e-4     # PPU 与 CPU 的算子实现不同，fp32 下允许的数值差
REPEAT_TOLERANCE = 1e-6   # index_add 这类算子在加速卡上不保证逐位确定
BATCH_SIZES = (1, 8, 32)


def repo_anchor() -> dict:
    def git(*args):
        try:
            return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True,
                                  text=True, timeout=15).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    return {"path": str(ROOT), "commit": git("rev-parse", "HEAD") or None,
            "dirty": bool(git("status", "--porcelain"))}


def distribution(name: str) -> str | None:
    try:
        from importlib import metadata
        return metadata.version(name)
    except Exception:  # noqa: BLE001 - 版本信息缺失不应阻断核对
        return None


def flatten(value) -> list[float]:
    """多头输出按任务名展开，便于逐元素比较。"""
    if isinstance(value, dict):
        return [item for task in sorted(value) for item in value[task]]
    return [value]


def max_abs_diff(left, right) -> float:
    """两组输出逐元素比较的最大绝对差；请求数或任一输出的元素数不同都显式报错。

    不用 zip 直接截断：长度不一致往往意味着输出缺失，不能被悄悄吞掉。
    """
    if len(left) != len(right):
        raise ValueError("outputs have different shapes")
    worst = 0.0
    for x, y in zip(left, right):
        a, b = flatten(x), flatten(y)
        if len(a) != len(b):
            raise ValueError("outputs have different shapes")
        worst = max(worst, max((abs(p - q) for p, q in zip(a, b)), default=0.0))
    return worst


def load_example() -> dict:
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


def payloads(model_id: str, dims: dict, n: int, seed: int) -> list[dict]:
    if model_id == "deepfm":
        return [{"nnz": 2 + (seed + i) % 30,
                 "indices": [[j % dims["fields"], (seed * 977 + i * 31 + j * 7) % dims["vocab"]]
                             for j in range(2 + (seed + i) % 30)],
                 "values": [round(0.5 + ((seed + j) % 50) / 100.0, 4)
                            for j in range(2 + (seed + i) % 30)],
                 "dense": [round(((seed + j) % 41 - 20) / 20.0, 4) for j in range(dims["dense_dim"])]}
                for i in range(n)]
    if model_id == "din":
        return [{"sequence_length": 4 + (seed * 3 + i) % 40,
                 "target_item": (seed * 611 + i) % dims["item_vocab"],
                 "target_cate": (seed * 7 + i) % dims["cate_vocab"],
                 "item_ids": [(seed * 131 + i * 17 + j * 17) % dims["item_vocab"]
                              for j in range(4 + (seed * 3 + i) % 40)],
                 "cate_ids": [j % dims["cate_vocab"] for j in range(4 + (seed * 3 + i) % 40)]}
                for i in range(n)]
    return [{"sample_count": 1 + (seed + i) % 3,
             "features": [round(((k * 29 + seed * 13 + i) % 97 - 48) / 48.0, 4)
                          for k in range((1 + (seed + i) % 3) * dims["feature_dim"])]}
            for i in range(n)]


def backend_for(binding: dict, device: str, dtype: str = "float32"):
    from flagscheduler.backends import create_backend
    from flagscheduler.config import BindingConfig
    options = {**binding["options"], "device": device, "dtype": dtype, "seed": 7}
    return create_backend(BindingConfig(id=binding["id"], model=binding["model"],
                                        backend=binding["backend"], options=options,
                                        policy=binding["policy"]))


def execute(backend, batch: list[dict], tag: str) -> list:
    from flagscheduler.contracts import ExecutionInput
    outputs = backend.execute([ExecutionInput(f"{tag}-{i}", payload) for i, payload in enumerate(batch)])
    if [o.request_id for o in outputs] != [f"{tag}-{i}" for i in range(len(batch))]:
        raise RuntimeError("backend returned outputs out of order or incomplete")
    return [output.value for output in outputs]


def in_range(outputs) -> bool:
    """一批输出（标量或多头字典）里的每个数都有限且落在 [0, 1]。"""
    return all(math.isfinite(item) and 0.0 <= item <= 1.0
               for output in outputs for item in flatten(output))


def check_model(binding: dict, device: str) -> dict:
    """一个模型的 CPU / 被测设备数值对照：三个批规模、两种 dtype、重复执行确定性、耗时。

    device 是被测设备（真卡核对时为 "ppu"）；离线验证脚本自身逻辑时可以传 "cpu"。
    """
    model_id, dims = binding["id"], binding["options"]["dims"]
    cpu = backend_for(binding, "cpu")
    ppu = backend_for(binding, device)
    result = {"device_under_test": device, "dims": dims, "device_info": ppu.device_info, "batches": []}
    worst, repeat_worst, slowest = 0.0, 0.0, 0.0
    for size in BATCH_SIZES:
        batch = payloads(model_id, dims, size, seed=size)
        reference = execute(cpu, batch, f"cpu-{size}")
        started = time.monotonic()
        actual = execute(ppu, batch, f"ppu-{size}")
        elapsed_ms = (time.monotonic() - started) * 1000
        again = execute(ppu, batch, f"ppu-again-{size}")
        diff = max_abs_diff(reference, actual)
        repeat = max_abs_diff(actual, again)
        worst, repeat_worst, slowest = max(worst, diff), max(repeat_worst, repeat), max(slowest, elapsed_ms)
        result["batches"].append({"size": size, "max_abs_diff_vs_cpu": diff,
                                  "max_abs_diff_repeat": repeat, "ppu_ms": round(elapsed_ms, 3),
                                  "in_range": in_range(actual)})
    result["float32_max_abs_diff"] = worst
    result["float32_repeat_max_abs_diff"] = repeat_worst
    result["max_batch_ppu_ms"] = round(slowest, 3)

    half = backend_for(binding, device, "float16")
    half_diff, half_ok = 0.0, True
    for size in BATCH_SIZES:
        batch = payloads(model_id, dims, size, seed=size)
        reference = execute(cpu, batch, f"cpu16-{size}")
        outputs = execute(half, batch, f"ppu16-{size}")
        half_diff = max(half_diff, max_abs_diff(reference, outputs))
        half_ok = half_ok and in_range(outputs)
    result["float16_max_abs_diff_vs_cpu_float32"] = half_diff  # 仅记录，不参与判定
    result["float16_in_range"] = half_ok
    return result


def check_runtime(example: dict, device: str) -> dict:
    """三个模型都放到被测设备上，经 NodeRuntime 走完接纳、组批、执行、完成。"""
    from flagscheduler.config import parse_config
    from flagscheduler.contracts import Request
    from flagscheduler.runtime import NodeRuntime

    data = json.loads(json.dumps(example))
    for binding in data["bindings"]:
        binding["options"]["device"] = device
    references, requests = {}, []
    for binding in data["bindings"]:
        model_id, dims = binding["id"], binding["options"]["dims"]
        batch = payloads(model_id, dims, 16, seed=3)
        references.update({f"{model_id}-{i}": value
                           for i, value in enumerate(execute(backend_for(binding, "cpu"), batch, f"ref-{model_id}"))})
        requests += [Request(f"{model_id}-{i}", model_id, payload, priority=i % 3)
                     for i, payload in enumerate(batch)]

    async def scenario():
        node = NodeRuntime(parse_config(data))
        await node.start()
        futures = [node.submit(request) for request in requests]
        await node.stop()
        return node, await asyncio.gather(*futures)

    started = time.monotonic()
    node, results = asyncio.run(asyncio.wait_for(scenario(), timeout=300))
    worst = max(max_abs_diff([references[r["request_id"]]], [r["output"]])
                for r in results if r["status"] == "completed")
    return {"completed": sum(r["status"] == "completed" for r in results),
            "total": len(results), "max_abs_diff_vs_cpu": worst,
            "devices": {b["id"]: b["device"]["device"] for b in node.snapshot()["bindings"]},
            "batches": [event["size"] for event in node.snapshot()["recent_batches"]],
            "wall_ms": round((time.monotonic() - started) * 1000, 1)}


def judge(report: dict) -> tuple[bool, list[dict]]:
    checks = []

    def add(name, ok, detail):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    for model_id, result in report["models"].items():
        add(f"[{model_id}] float32：PPU 与 CPU 最大绝对差 ≤ {FP32_TOLERANCE}",
            result["float32_max_abs_diff"] <= FP32_TOLERANCE, result["float32_max_abs_diff"])
        add(f"[{model_id}] 同 seed 两次 PPU 执行最大差 ≤ {REPEAT_TOLERANCE}",
            result["float32_repeat_max_abs_diff"] <= REPEAT_TOLERANCE,
            result["float32_repeat_max_abs_diff"])
        add(f"[{model_id}] float16 输出有限且落在 [0, 1]", result["float16_in_range"],
            {"max_abs_diff_vs_cpu_float32": result["float16_max_abs_diff_vs_cpu_float32"]})
    runtime = report["runtime"]
    add("[runtime] 请求全部完成", runtime["completed"] == runtime["total"],
        {"completed": runtime["completed"], "total": runtime["total"]})
    add(f"[runtime] 输出与 CPU 的最大差 ≤ {FP32_TOLERANCE}", runtime["max_abs_diff_vs_cpu"] <= FP32_TOLERANCE,
        runtime["max_abs_diff_vs_cpu"])
    expected_torch_device = report.get("torch_device", report["device"])
    label = (f"[runtime] 三个 binding 都在 {expected_torch_device} 上"
             if expected_torch_device == report["device"]
             else f"[runtime] 三个 binding 都在 {expected_torch_device}（{report['device']} 适配）上")
    add(label, set(runtime["devices"].values()) == {expected_torch_device}, runtime["devices"])
    return all(check["pass"] for check in checks), checks


def verdict(report: dict) -> tuple[int, list[str]]:
    """已判定的报告 -> （退出码，输出行）。PASS/0、FAIL/1。"""
    env, runtime = report["environment"], report["runtime"]
    device = report["device"]
    lines = [f"torch {env['torch']} | vllm {env.get('vllm')} | flag_gems {env.get('flag_gems')} | "
             f"{env['device_name']} | {env['ppu_visible']} device(s) visible"]
    for model_id, result in report["models"].items():
        lines.append(f"[{model_id}] fp32 diff vs CPU {result['float32_max_abs_diff']:.3e} | "
                     f"repeat {result['float32_repeat_max_abs_diff']:.3e} | "
                     f"fp16 diff {result['float16_max_abs_diff_vs_cpu_float32']:.3e} | "
                     f"max batch {result['max_batch_ppu_ms']} ms")
    lines.append(f"[runtime] {runtime['completed']}/{runtime['total']} completed on "
                 f"{sorted(set(runtime['devices'].values()))} | diff vs CPU "
                 f"{runtime['max_abs_diff_vs_cpu']:.3e} | batches {runtime['batches']}")
    passed, checks = judge(report)
    report["checks"] = checks  # 证据文件与退出码同源
    failed = [check for check in checks if not check["pass"]]
    lines += [f"[FAIL] {check['check']}: {check['detail']}" for check in failed]
    lines.append(f"{len(checks) - len(failed)}/{len(checks)} checks passed")
    if failed:
        lines.append(f"overall: FAIL — {device} 上的数值或链路不符合判据")
        return 1, lines
    lines.append(f"overall: PASS — {device} 输出与 CPU 一致，经 NodeRuntime 的链路全部完成")
    return 0, lines


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="torch-predict PPU (T-Head) real-device check "
                                                 "(run inside a container with an alixpu PPU device mapped)")
    parser.add_argument("--output", help="write the evidence JSON here")
    args = parser.parse_args(argv)
    report = {"schema": "flagscheduler.torch-predict-ppu-check/v1", "kind": "real-device",
              "executed_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
              "python": platform.python_version(), "repo": repo_anchor()}
    try:
        import torch
        if getattr(torch, "cuda", None) is None or not torch.cuda.is_available():
            count = torch.cuda.device_count() if getattr(torch, "cuda", None) is not None else 0
            raise RuntimeError(
                f"no PPU is visible in this container (device_count={count}); "
                "map one idle /dev/alixpu_ppu<N> plus /dev/alixpu and /dev/alixpu_ctl, "
                "and pass CUDA_VISIBLE_DEVICES=0 for a single mapped card")
        report["environment"] = {
            "torch": torch.__version__, "device_name": torch.cuda.get_device_name(0),
            "ppu_visible": torch.cuda.device_count(),
            "device_properties": str(torch.cuda.get_device_properties(0)),
            "vllm": distribution("vllm"), "flag_gems": distribution("flag_gems")}
        example = load_example()
        report["device"] = "ppu"
        report["torch_device"] = "cuda"
        report["models"] = {}
        for binding in example["bindings"]:
            if binding["backend"] != "torch-predict":
                continue
            started = time.monotonic()
            report["models"][binding["id"]] = check_model(binding, report["device"])
            report["models"][binding["id"]]["total_device_seconds"] = round(time.monotonic() - started, 2)
        report["runtime"] = check_runtime(example, report["device"])
        code, lines = verdict(report)  # 判定并把 checks 写进报告
    except Exception as exc:  # noqa: BLE001 - 任何无法完成判定的异常都归 ERROR
        report["error"] = {"type": type(exc).__name__, "message": str(exc)[:2000]}
        if args.output:
            _write(args.output, report)
        print(f"overall: ERROR — 无法下判定: {type(exc).__name__}: {str(exc)[:400]}")
        return 2
    if args.output:
        _write(args.output, report)
    print("\n".join(lines))
    return code


def _write(path, report) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
                          encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
