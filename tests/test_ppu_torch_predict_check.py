"""真卡核对脚本 scripts/ppu_torch_predict_check.py 的离线验证。

真卡时间宝贵，脚本要一次跑对，所以先在无卡环境里用它自己把自己过一遍：用 CPU 当
被测设备，负载生成、数值比较、经 NodeRuntime 的链路、判定与退出码都要能工作；再把
结果改坏，确认判据会报 FAIL；没有可见 PPU 时，脚本必须以 ERROR / 2 退出，而不是
给出 PASS。
"""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "ppu_torch_predict_check", ROOT / "scripts" / "ppu_torch_predict_check.py")
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)


def ppu_visible() -> bool:
    """真检测当前进程看到的是否是 T-Head PPU（torch.cuda 命名空间下设备名含 PPU）。"""
    if getattr(torch, "cuda", None) is None or not torch.cuda.is_available():
        return False
    try:
        return "PPU" in torch.cuda.get_device_name(0).upper()
    except Exception:  # noqa: BLE001
        return False


@pytest.fixture
def cpu_as_device(monkeypatch):
    """自检时把 CPU 当被测设备。float16 本不允许在 CPU 上运行，这里仅为自检放行。"""
    from flagscheduler import torch_predict
    prepare = torch_predict.prepare_torch_device

    def allow_test_precision(torch, spec, dtype, seed, *, adapter=None):
        if spec == "cpu" and dtype == "float16":
            dtype = "float32"
        return prepare(torch, spec, dtype, seed, adapter=adapter)

    monkeypatch.setattr(torch_predict, "prepare_torch_device", allow_test_precision)


def build(device="cpu"):
    example = check.load_example()
    report = {"device": device, "models": {}, "environment": {
        "torch": torch.__version__, "vllm": None, "flag_gems": None,
        "device_name": "cpu", "ppu_visible": 0}}
    for binding in example["bindings"]:
        report["models"][binding["id"]] = check.check_model(binding, device)
    report["runtime"] = check.check_runtime(example, device)
    return report


def failing(checks):
    return {item["check"] for item in checks if not item["pass"]}


def test_script_passes_when_the_device_matches_cpu(cpu_as_device):
    report = build()
    passed, checks = check.judge(report)
    assert passed, [item for item in checks if not item["pass"]]
    assert len(checks) == 3 * 3 + 3  # 三个模型各三条判据，运行时链路三条
    assert all(model["float32_max_abs_diff"] == 0.0 for model in report["models"].values())
    assert all(model["float16_in_range"] for model in report["models"].values())
    assert report["runtime"]["completed"] == report["runtime"]["total"] == 48
    assert set(report["runtime"]["devices"].values()) == {"cpu"}
    code, lines = check.verdict(report)
    assert code == 0 and lines[-1].startswith("overall: PASS")


@pytest.mark.parametrize("field", ["float32_max_abs_diff", "float32_repeat_max_abs_diff"])
def test_script_detects_numeric_deviation(cpu_as_device, field):
    report = build()
    report["models"]["din"][field] = 1.0
    passed, checks = check.judge(report)
    assert not passed and len(failing(checks)) == 1
    assert "[din]" in next(iter(failing(checks)))
    code, lines = check.verdict(report)
    assert code == 1 and lines[-1].startswith("overall: FAIL")
    assert any(line.startswith("[FAIL] [din]") for line in lines)


def test_script_detects_out_of_range_half_outputs(cpu_as_device):
    report = build()
    report["models"]["mmoe"]["float16_in_range"] = False
    assert not check.judge(report)[0]
    assert "[mmoe] float16" in next(iter(failing(check.judge(report)[1])))


def test_script_detects_incomplete_or_misplaced_runtime_requests(cpu_as_device):
    report = build()
    report["runtime"]["completed"] -= 1
    assert "[runtime] 请求全部完成" in failing(check.judge(report)[1])

    report = build()
    report["device"] = "ppu"  # 报告声称测的是 ppu，binding 实际在 CPU 上
    assert "[runtime] 三个 binding 都在 ppu 上" in failing(check.judge(report)[1])


def test_comparison_helpers():
    with pytest.raises(ValueError, match="different shapes"):
        check.max_abs_diff([{"ctr": [1.0]}], [{"ctr": [1.0, 2.0]}])
    assert check.max_abs_diff([0.5, {"b": [0.25], "a": [0.75]}], [0.5, {"a": [0.75], "b": [0.25]}]) == 0.0
    assert check.max_abs_diff([0.5], [0.25]) == 0.25
    # 多头输出按任务名展开比较，与字典里的键顺序无关
    assert check.flatten({"b": [1, 2], "a": [3]}) == [3, 1, 2]


def test_script_exits_with_error_when_no_ppu_is_visible(tmp_path):
    if ppu_visible():
        pytest.skip("an PPU is visible in this process; the live path is the real check")
    evidence = tmp_path / "evidence.json"
    proc = subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts" / "ppu_torch_predict_check.py"),
         "--output", str(evidence)],
        cwd=ROOT, env={**os.environ, "FLAGSCHEDULER_PPU_TEST": "0"},
        capture_output=True, text=True, timeout=600)
    assert proc.returncode == 2, proc.stdout[-800:] + proc.stderr[-800:]
    assert "overall: ERROR" in proc.stdout and "overall: PASS" not in proc.stdout
    report = json.loads(evidence.read_text(encoding="utf-8"))
    assert report["error"]["type"] in {"RuntimeError", "ImportError", "ModuleNotFoundError"}
