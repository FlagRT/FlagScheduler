#!/usr/bin/env python3
"""多模型推理服务切片——离线核对单入口（三态自判定）。

在一个 Python 解释器里跑完能在无设备进程里验证的全部内容，把各集合的结果汇总成
``summary.json``（schema ``flagrt.case-summary/v1``）。完整日志留在工作目录（默认
``/tmp/flagscheduler-service-slice-<时间戳>/``），仓内只应保存 summary.json 与截选。

集合：
  core       既有全套回归 + 派发边界 + 引擎调度器纯逻辑 + vllm-engine 后端 + V2 codec
  repro      派发边界缺陷的复现脚本（必须 PASS / 0）
  service    V2 服务层：经真实 FastAPI 应用与 Uvicorn 进程调用两个模型
  scheduler  已安装 vLLM 时用真实 Scheduler 类做原生 vs 自定义对照（需显式开启：
             FLAGSCHEDULER_VLLM_SCHEDULER_TESTS=1）

判定：
  overall: PASS / 0   已执行的判据全部通过
  overall: FAIL / 1   有判据失败（缺陷复现）
  overall: ERROR / 2  无法下判定（缺 pytest、用例收集失败等环境问题），不计入前两者
未执行的集合不参与判定，但逐项列在 summary 的 not_executed 里——沉默会被读成"通过"。

这个入口验证的是离线可核对的部分；真机上的引擎行为（AsyncLLM 候选提交、设备执行）
与真机 DIN 权重不在其范围内，须另行验收。

用法：
    python scripts/verify_service_slice.py [--work-dir DIR] [--offline]
                                           [--with-vllm-scheduler] [--image-ref REF --image-id ID]
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata as metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import xml.etree.ElementTree as ElementTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # 以脚本方式启动时也能导入 flagscheduler
PASS, FAIL, ERROR = "PASS", "FAIL", "ERROR"
SERVICE_TESTS = "tests/test_v2_service.py"
SCHEDULER_OPT_IN = "FLAGSCHEDULER_VLLM_SCHEDULER_TESTS"


def distribution(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def git(*args) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True,
                              text=True, timeout=15).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def junit_tests(path: Path) -> tuple[dict[str, str], dict]:
    """JUnit XML -> (用例 -> pass/fail/error/skip, 计数)。"""
    if not path.is_file():
        return {}, {}
    root = ElementTree.parse(path).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    tests = {}
    for case in suite.iter("testcase"):
        name = f"{case.get('classname', '')}::{case.get('name')}"
        if case.find("error") is not None:
            tests[name] = "error"
        elif case.find("failure") is not None:
            tests[name] = "fail"
        elif case.find("skipped") is not None:
            tests[name] = "skip"
        else:
            tests[name] = "pass"
    counts = {status: sum(1 for value in tests.values() if value == status)
              for status in ("pass", "fail", "error", "skip")}
    counts["total"] = len(tests)
    return tests, counts


class Runner:
    def __init__(self, work_dir: Path, env: dict):
        self.work_dir = work_dir
        (work_dir / "tmp").mkdir(parents=True, exist_ok=True)
        # 与 scripts/test_flagscheduler.sh 相同的隔离约定，但路径由本入口显式给出：
        # 那个外壳脚本把 tests/ 写死在 pytest 参数里，不适合只跑某个集合。
        self.env = {**env, "PYTHONDONTWRITEBYTECODE": "1", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                    "TMPDIR": str(work_dir / "tmp")}
        self.sets: dict[str, dict] = {}

    def _log(self, name: str) -> Path:
        return self.work_dir / f"{name}.log"

    def record(self, name: str, state: str | None, **fields) -> None:
        self.sets[name] = {"state": state, **fields}

    def skip(self, name: str, reason: str) -> None:
        self.record(name, None, reason=reason)
        print(f"[skip] {name}: {reason}")

    def command(self, name: str, argv: list[str]) -> int | None:
        log = self._log(name)
        started = time.monotonic()
        with log.open("w", encoding="utf-8") as sink:
            try:
                code = subprocess.run(argv, cwd=ROOT, env=self.env, stdout=sink,
                                      stderr=subprocess.STDOUT, timeout=3600).returncode
            except (OSError, subprocess.SubprocessError) as exc:
                sink.write(f"\n[verify] could not run: {exc}\n")
                print(f"[error] {name}: {exc} (log: {log})")
                return None
        self.sets.setdefault(name, {})["log"] = str(log)
        self.sets[name]["seconds"] = round(time.monotonic() - started, 1)
        return code

    def pytest(self, name: str, arguments: list[str]) -> str:
        report = self.work_dir / f"{name}-junit.xml"
        # basetemp 必须落在仓库内：catalog 要求测试传入的调度器状态目录位于项目目录下
        # （scripts/test_flagscheduler.sh 出于同一原因把它放在仓库的 .tmp/）。日志与
        # summary 仍留在工作目录。
        basetemp = ROOT / ".tmp" / f"verify-{name}-pytest"
        basetemp.parent.mkdir(parents=True, exist_ok=True)  # 全新检出时 .tmp/ 可能还不存在
        code = self.command(name, [sys.executable, "-B", "-m", "pytest", *arguments, "-q",
                                   "-p", "no:warnings", "-p", "no:cacheprovider",
                                   f"--basetemp={basetemp}", f"--junitxml={report}"])
        if code is None:
            self.record(name, ERROR, reason="pytest could not be started")
            return ERROR
        tests, counts = junit_tests(report)
        self.sets[name].update(tests=tests, counts=counts, junit=str(report), exit_code=code,
                               basetemp=str(basetemp))
        # pytest: 0 全过；1 有失败；2 被中断；3 内部错误；4 用法错误；5 没有收集到用例。
        state = PASS if code == 0 and counts.get("total") else FAIL if code == 1 else ERROR
        if code == 1 and not (counts.get("fail") or counts.get("error")):
            state = ERROR  # 退出码说有失败，但报告里找不到：不能当作已复现
        if counts.get("total") and not (counts.get("pass") or counts.get("fail") or counts.get("error")):
            # 一条都没真正执行（全部被跳过）：是"未执行"，不是通过。
            self.sets[name].update(state=None, reason=f"all {counts['total']} tests were skipped in this interpreter")
            print(f"[skip] {name}: {self.sets[name]['reason']}")
            return "SKIP"
        self.sets[name]["state"] = state
        print(f"[{state.lower()}] {name}: {counts}")
        return state

    def judged_command(self, name: str, argv: list[str], output: Path | None = None) -> str:
        """运行一个自带三态判定的脚本：退出码 0/1/2 直接对应 PASS/FAIL/ERROR。"""
        code = self.command(name, argv)
        if code is None:
            self.record(name, ERROR, reason="command could not be started")
            return ERROR
        state = {0: PASS, 1: FAIL, 2: ERROR}.get(code, ERROR)
        self.sets[name]["state"] = state
        self.sets[name]["exit_code"] = code
        if output is not None and output.is_file():
            self.sets[name]["evidence"] = str(output)
        print(f"[{state.lower()}] {name}: exit code {code} (log: {self._log(name)})")
        return state


def collect(sets: dict) -> dict:
    """各集合的状态 -> 判定、已执行/未执行清单、用例表与计数（summary 的全部判定内容）。

    未执行的集合（state 为空）不参与判定，但必须列在 not_executed 里。
    """
    executed = {name: entry["state"] for name, entry in sets.items() if entry.get("state")}
    not_executed = {name: entry.get("reason", "not executed")
                    for name, entry in sets.items() if not entry.get("state")}
    if not executed or any(state == ERROR for state in executed.values()):
        result = ERROR
    elif any(state == FAIL for state in executed.values()):
        result = FAIL
    else:
        result = PASS
    tests: dict[str, str] = {}
    counts = {"total": 0, "passed": 0, "failed": 0, "errors": 0, "skipped": 0}
    for name in ("core", "repro", "service", "scheduler"):
        entry = sets.get(name)
        if entry is None or not entry.get("state"):
            continue
        if "tests" in entry:  # pytest 集合：逐用例记录
            tests.update({f"{name}/{case}": status for case, status in entry["tests"].items()})
            for key, status in (("passed", "pass"), ("failed", "fail"),
                                ("errors", "error"), ("skipped", "skip")):
                counts[key] += (entry.get("counts") or {}).get(status, 0)
        else:  # 自带三态判定的脚本：整体记为一条
            status = {PASS: "pass", FAIL: "fail", ERROR: "error"}[entry["state"]]
            tests[f"{name} (exit code {entry.get('exit_code')})"] = status
            counts[{"pass": "passed", "fail": "failed", "error": "errors"}[status]] += 1
    counts["total"] = sum(counts[key] for key in ("passed", "failed", "errors", "skipped"))
    return {"result": result, "executed": executed, "not_executed": not_executed,
            "tests": tests, "counts": counts}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Offline verification entry for the "
                                                 "multi-model OIP V2 service slice")
    parser.add_argument("--work-dir", help="Directory for logs and summary.json "
                                           "(default /tmp/flagscheduler-service-slice-<timestamp>)")
    parser.add_argument("--offline", action="store_true",
                        help="Run without an accelerator: keep vendor plugins and the device "
                             "backend from loading (process environment only)")
    parser.add_argument("--with-vllm-scheduler", action="store_true",
                        help=f"Also run the real-vLLM-scheduler comparison (sets {SCHEDULER_OPT_IN}=1)")
    parser.add_argument("--image-ref", help="Declared image reference of the running environment")
    parser.add_argument("--image-id", help="Declared image id of the running environment")
    parser.add_argument("--env-dir", help="Runtime environment directory, if started via up.sh")
    args = parser.parse_args(argv)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    work_dir = Path(args.work_dir or f"/tmp/flagscheduler-service-slice-{stamp}")
    work_dir.mkdir(parents=True, exist_ok=True)
    overrides = {}
    if args.offline:
        from flagscheduler.integrations.engine_scheduler_check import prepare_offline_environment
        overrides = prepare_offline_environment()  # 只改本进程环境，随后同步给子进程
    env = dict(os.environ)
    if args.with_vllm_scheduler:
        env[SCHEDULER_OPT_IN] = "1"
    else:
        env.pop(SCHEDULER_OPT_IN, None)

    runner = Runner(work_dir, env)
    print(f"work dir: {work_dir}")
    core = runner.pytest("core", ["tests/", f"--ignore={SERVICE_TESTS}"])
    if core == "SKIP":
        runner.record("core", ERROR, reason="the regression suite did not execute any test")
        core = ERROR
    repro = runner.judged_command("repro", [sys.executable, "-B",
                                            "scripts/repro_dispatch_boundary.py", "--verbose"])
    if any(importlib.util.find_spec(name) is None for name in ("fastapi", "uvicorn", "httpx")):
        runner.skip("service", "FastAPI HTTP test dependencies are missing in this interpreter "
                                "(pip install flagscheduler[api,test])")
    else:
        runner.pytest("service", [SERVICE_TESTS])
    if not args.with_vllm_scheduler:
        runner.skip("scheduler", f"not requested (pass --with-vllm-scheduler, or set {SCHEDULER_OPT_IN}=1)")
    elif importlib.util.find_spec("vllm") is None:
        runner.skip("scheduler", "vLLM is not installed in this interpreter")
    else:
        check = runner.judged_command(
            "scheduler", [sys.executable, "-B", "-m", "flagscheduler.integrations.engine_scheduler_check",
                          "--output", str(work_dir / "engine-scheduler-check.json")],
            output=work_dir / "engine-scheduler-check.json")

    collected = collect(runner.sets)
    summary = {
        "schema": "flagrt.case-summary/v1",
        "case": "flagscheduler-oip-v2-service-slice",
        "executed_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "result": collected["result"],
        "scope": "offline verification only; on-device engine behaviour and real DIN weights "
                 "are not covered by this summary",
        "criteria": {
            "core": "existing regression suite plus dispatch boundary, engine scheduler logic, "
                    "vllm-engine backend and V2 codecs all pass",
            "repro": "scripts/repro_dispatch_boundary.py exits 0 (cancelled/expired selected "
                     "requests never reach the backend)",
            "service": f"{SERVICE_TESTS}: both models through the real FastAPI app and a real "
                       "Uvicorn process",
            "scheduler": "real-vLLM-scheduler native vs FlagScheduler comparison exits 0",
        },
        "counts": collected["counts"],
        "sets": runner.sets,
        "tests": collected["tests"],
        "not_executed": collected["not_executed"],
        "image": {"ref": args.image_ref, "id": args.image_id,
                  "source": "caller-declared; not re-verified by this script" if args.image_ref or args.image_id else None},
        "env": {
            "dir": args.env_dir,
            "kind": "runtime environment directory" if args.env_dir else
                    "ad-hoc process (not started via up.sh --strict)",
            "python": platform.python_version(), "executable": sys.executable,
            "repo": {"path": str(ROOT), "commit": git("rev-parse", "HEAD"),
                     "dirty": bool(git("status", "--porcelain"))},
            "packages": {name: distribution(name) for name in
                         ("vllm", "vllm-ascend", "torch", "fastapi", "starlette", "uvicorn", "httpx")},
            "overrides": overrides,
        },
    }
    (work_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")
    print(f"summary: {work_dir / 'summary.json'}")
    print(f"executed: {collected['executed']}")
    if collected["not_executed"]:
        print(f"not executed: {collected['not_executed']}")
    print(f"overall: {collected['result']}")
    return {PASS: 0, FAIL: 1, ERROR: 2}[collected["result"]]


if __name__ == "__main__":
    sys.exit(main())
