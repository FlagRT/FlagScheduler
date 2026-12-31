"""Regression tests for scripts/npu_lifecycle_check.py StageWatcher event sync."""
from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
import sys

import pytest

from flagscheduler.observe import EventBus

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/npu_lifecycle_check.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("npu_lifecycle_check", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["npu_lifecycle_check"] = module
    spec.loader.exec_module(module)
    return module


def test_stage_watcher_captures_transient_selected_before_completion():
    mod = _load_script()

    async def scenario():
        bus = EventBus()
        watcher = mod.StageWatcher(bus)
        try:
            bus.emit("request_accepted", request_id="cancel-1")
            waiter = asyncio.create_task(watcher.wait_stage("cancel-1", "selected", timeout=1.0))
            await asyncio.sleep(0)
            # Emit selected -> submitted -> finished in the same tick (polling would miss selected).
            bus.emit("batch_selected", request_ids=["cancel-1"])
            bus.emit("batch_dispatched", request_ids=["cancel-1"])
            bus.emit("request_finished", request_id="cancel-1", status="completed")
            stage = await waiter
            assert stage == "selected"
            assert watcher.stages_seen("cancel-1") == ["queued", "selected", "submitted", "finished"]
        finally:
            watcher.close()

    asyncio.run(scenario())


def test_stage_watcher_fails_fast_when_request_finishes_without_expected_stage():
    mod = _load_script()

    async def scenario():
        bus = EventBus()
        watcher = mod.StageWatcher(bus)
        try:
            bus.emit("request_accepted", request_id="cancel-1")
            bus.emit("request_finished", request_id="cancel-1", status="cancelled")
            with pytest.raises(AssertionError, match="cancel-1 未出现阶段.*cancelled"):
                await watcher.wait_stage("cancel-1", "selected", timeout=2.0)
        finally:
            watcher.close()

    asyncio.run(scenario())


def test_stage_watcher_wait_status_checks_terminal_value():
    mod = _load_script()

    async def scenario():
        bus = EventBus()
        watcher = mod.StageWatcher(bus)
        try:
            waiter = asyncio.create_task(watcher.wait_status("expire-1", "timed_out", timeout=1.0))
            await asyncio.sleep(0)
            bus.emit("request_finished", request_id="expire-1", status="timed_out")
            assert await waiter == "timed_out"

            bus.emit("request_finished", request_id="oops-1", status="completed")
            with pytest.raises(AssertionError, match="oops-1 终态为 completed"):
                await watcher.wait_status("oops-1", "timed_out", timeout=1.0)
        finally:
            watcher.close()

    asyncio.run(scenario())
