"""FlagScheduler: node-local inference orchestration."""
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version

try:
    __version__ = _dist_version("flagscheduler")
except PackageNotFoundError:  # running from a source checkout
    # Keep in sync with pyproject.toml; tests/test_version_metadata.py enforces it.
    __version__ = "0.2.0"
