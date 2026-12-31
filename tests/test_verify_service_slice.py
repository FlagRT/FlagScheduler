"""离线核对单入口的三态转换：PASS / FAIL / ERROR，以及"全部跳过 = 未执行"。

用临时目录里的微型测试文件直接驱动 scripts/verify_service_slice.py 的 Runner，
不跑真实套件。判据来自 CASE-TEMPLATE 的三态口径：退出码与判定行必须让执行者无需
人工判读日志；一条都没真正执行的集合不能算通过。
"""
import importlib.util
import os
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "verify_service_slice", ROOT / "scripts" / "verify_service_slice.py")
verify = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify)


@pytest.fixture
def runner(tmp_path):
    return verify.Runner(tmp_path, env=dict(os.environ))


def statuses(runner, name="probe") -> dict[str, str]:
    """用例名（去掉 pytest 按路径生成的包前缀）-> 状态。"""
    return {case.rsplit("::", 1)[-1]: status for case, status in runner.sets[name]["tests"].items()}


def write(tmp_path, body: str) -> str:
    path = tmp_path / "test_probe.py"
    path.write_text(body, encoding="utf-8")
    return str(path)


def test_passing_tests_are_pass(runner, tmp_path):
    assert runner.pytest("probe", [write(tmp_path, "def test_ok():\n    assert True\n")]) == "PASS"
    assert runner.sets["probe"]["counts"] == {"pass": 1, "fail": 0, "error": 0, "skip": 0, "total": 1}
    assert statuses(runner) == {"test_ok": "pass"}


def test_pytest_temp_files_stay_inside_the_repository(tmp_path, monkeypatch):
    # 工作目录可以在 /tmp，但 pytest 的 basetemp 必须在仓库内：catalog 要求测试传入的
    # 调度器状态目录位于项目目录下，否则十余条既有用例会在默认工作目录下失败。
    # 用一个还没有 .tmp/ 的全新"仓库目录"，覆盖全新检出时的情况。
    fresh = tmp_path / "fresh-checkout"
    fresh.mkdir()
    monkeypatch.setattr(verify, "ROOT", fresh)
    runner = verify.Runner(tmp_path / "work", env=dict(os.environ))
    assert runner.pytest("probe", [write(tmp_path, "def test_ok():\n    assert True\n")]) == "PASS"
    assert Path(runner.sets["probe"]["basetemp"]).is_relative_to(fresh)
    assert not (tmp_path / "work" / "probe-pytest").exists()  # 临时文件不落在工作目录


def test_a_failing_test_is_fail_not_error(runner, tmp_path):
    assert runner.pytest("probe", [write(tmp_path, "def test_bad():\n    assert 1 == 2\n")]) == "FAIL"
    assert statuses(runner) == {"test_bad": "fail"}


def test_a_body_exception_is_a_failure_while_a_setup_error_is_an_error(runner, tmp_path):
    # JUnit 语义：用例体内抛异常是 failure；fixture/收集阶段的错误才是 error。
    runner.pytest("probe", [write(tmp_path, "def test_boom():\n    raise RuntimeError('x')\n")])
    assert statuses(runner) == {"test_boom": "fail"}
    runner.pytest("setup", [write(tmp_path, (
        "import pytest\n\n\n@pytest.fixture\ndef broken():\n    raise RuntimeError('setup')\n\n\n"
        "def test_needs_fixture(broken):\n    assert True\n"))])
    assert runner.sets["setup"]["state"] == "FAIL" and statuses(runner, "setup") == {
        "test_needs_fixture": "error"}


def test_a_suite_that_cannot_be_collected_is_error(runner, tmp_path):
    assert runner.pytest("probe", [write(tmp_path, "this is not python\n")]) == "ERROR"


def test_a_missing_test_path_is_error(runner, tmp_path):
    assert runner.pytest("probe", [str(tmp_path / "does-not-exist.py")]) == "ERROR"


def test_all_tests_skipped_means_not_executed(runner, tmp_path):
    body = ("import pytest\n\n\n"
            "@pytest.mark.skip(reason='needs an accelerator')\n"
            "def test_device():\n    assert False\n")
    assert runner.pytest("probe", [write(tmp_path, body)]) == "SKIP"
    entry = runner.sets["probe"]
    assert entry["state"] is None and "were skipped" in entry["reason"]
    assert entry["counts"] == {"pass": 0, "fail": 0, "error": 0, "skip": 1, "total": 1}


def test_judged_scripts_map_exit_codes_to_three_states(runner, tmp_path):
    for body, expected in (("raise SystemExit(0)", "PASS"), ("raise SystemExit(1)", "FAIL"),
                           ("raise SystemExit(2)", "ERROR")):
        script = tmp_path / "probe_script.py"
        script.write_text(body, encoding="utf-8")
        name = f"probe-{expected.lower()}"
        assert runner.judged_command(name, [sys.executable, "-B", str(script)]) == expected
        assert runner.sets[name]["state"] == expected


def test_all_passed_is_pass_and_not_executed_sets_are_listed():
    collected = verify.collect({
        "core": {"state": "PASS", "tests": {"tests.test_a::test_one": "pass",
                                            "tests.test_b::test_two": "skip"},
                 "counts": {"pass": 1, "fail": 0, "error": 0, "skip": 1, "total": 2}},
        "repro": {"state": "PASS", "exit_code": 0},
        "service": {"state": None, "reason": "FastAPI HTTP test dependencies are missing in this interpreter"},
    })
    assert collected["result"] == "PASS"
    assert collected["executed"] == {"core": "PASS", "repro": "PASS"}
    # 未执行的集合不参与判定，但必须被列出来——沉默会被读成"通过"。
    assert collected["not_executed"] == {
        "service": "FastAPI HTTP test dependencies are missing in this interpreter"}
    assert collected["tests"] == {"core/tests.test_a::test_one": "pass",
                                  "core/tests.test_b::test_two": "skip",
                                  "repro (exit code 0)": "pass"}
    assert collected["counts"] == {"total": 3, "passed": 2, "failed": 0, "errors": 0, "skipped": 1}


def test_any_failure_is_fail_and_any_environment_problem_is_error():
    def sets(**overrides):
        base = {"core": {"state": "PASS", "tests": {}, "counts": {}},
                "repro": {"state": "PASS", "exit_code": 0}}
        base.update(overrides)
        return base

    assert verify.collect(sets(repro={"state": "FAIL", "exit_code": 1}))["result"] == "FAIL"
    assert verify.collect(sets(core={"state": "ERROR", "reason": "collection failed"}))["result"] == "ERROR"
    # 有环境问题时报 ERROR，而不是把其余通过的集合算成 PASS。
    assert verify.collect(sets(repro={"state": "FAIL", "exit_code": 1},
                               service={"state": "ERROR", "reason": "crashed"}))["result"] == "ERROR"
    # 一个集合都没执行：无法下判定。
    assert verify.collect({"core": {"state": None, "reason": "all 330 tests were skipped"}})["result"] == "ERROR"
    assert verify.junit_tests(Path("/nonexistent/junit.xml")) == ({}, {})
