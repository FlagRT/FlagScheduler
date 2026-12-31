"""版本元数据一致性：源码运行与安装后都应和 pyproject 对齐。"""
import tomllib
from pathlib import Path

import flagscheduler


def test_version_matches_pyproject():
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert flagscheduler.__version__ == data["project"]["version"]
