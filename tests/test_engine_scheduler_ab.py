"""真机验收脚本 examples/vllm_engine_scheduler_ab.py 的离线核对。

真机上的 vLLM 引擎这里没有。用一个"会做选择"的假引擎替代 ``create_engine``：它按
token 预算分步，从等待队列里挑选候选、写出与真实调度器同格式的选中记录、再完成请求。
这样 A/B 脚本经过的就是真实的 vllm-engine 后端、NodeRuntime 与选中记录读取链路；
只有"vLLM 引擎本身"是假的。真机上的行为须另行验收（脚本头的三态判定即为此设计）。
"""
import asyncio
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from fake_vllm import Collector, finished, install

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))

spec = importlib.util.spec_from_file_location(
    "vllm_engine_scheduler_ab", ROOT / "examples" / "vllm_engine_scheduler_ab.py")
ab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ab)

CONTROL_STEPS = [["r0", "r1", "r2", "r3"], ["r4", "r5", "r6"], ["r7"]]
POLICY_STEPS = [["r1", "r5", "r3", "r7", "r2", "r6"], ["r4"], ["r0"]]


class SelectiveEngine:
    """按 token 预算分步的假引擎：原生取队头，自定义取剩余 token 最少者。"""

    model_config = SimpleNamespace(max_model_len=1024)

    def __init__(self, *, control: bool, budget: int):
        self.control, self.budget = control, budget
        self.collectors, self.prompts, self.waiting = {}, {}, []
        self.loop, self.step_scheduled = None, False
        self.shutdown_called = False
        self.seq = 0

    async def add_request(self, request_id, prompt, params, priority=0):
        self.loop = asyncio.get_running_loop()
        self.collectors[request_id] = Collector(request_id)
        self.prompts[request_id] = prompt
        self.waiting.append(request_id)
        if not self.step_scheduled:  # 同步置位：连续到达的请求只排一个步任务
            self.step_scheduled = True
            self.loop.create_task(self._step())
        return self.collectors[request_id]

    async def _step(self):
        await asyncio.sleep(0.05)  # 一步的时延：期间其余候选陆续进入等待队列
        if not self.waiting:
            self.step_scheduled = False
            return
        tokens = {rid: len(self.prompts[rid].split()) for rid in self.waiting}
        order = list(self.waiting) if self.control else sorted(self.waiting, key=tokens.get)
        chosen, used = [], 0
        for rid in order:
            if used + tokens[rid] <= self.budget:
                chosen.append((rid, tokens[rid]))
                used += tokens[rid]
        self.seq += 1
        path = os.environ.get("FLAGSCHEDULER_SCHEDULER_TRACE")
        if path:  # 与真实调度器写出的记录同格式
            with open(path, "a", encoding="utf-8") as sink:
                sink.write(json.dumps({
                    "ts": time.time(), "seq": self.seq, "event": "engine_selected",
                    "scheduler": "Control" if self.control else "Policy",
                    "decision": "native_order" if self.control else "shortest_remaining_first",
                    "admitted": [{"request_id": self.collectors[rid].request_id, "new_tokens": count}
                                 for rid, count in chosen],
                    "resumed": []}) + "\n")
        for rid, count in chosen:
            self.waiting.remove(rid)
            self.collectors[rid].put(finished([count / 1000, 1.0, 0.5]))
        self.step_scheduled = bool(self.waiting)
        if self.waiting:
            self.loop.create_task(self._step())

    async def abort(self, request_id):
        self.collectors[request_id].put(finished([]))

    def shutdown(self):
        self.shutdown_called = True


def run_both_arms(tmp_path, monkeypatch, *, force_control=False):
    engines = []

    def create_engine(model_path, llm_options):
        control = force_control or llm_options["scheduler_cls"].endswith("FlagNativeScheduler")
        engine = SelectiveEngine(control=control, budget=llm_options["max_num_batched_tokens"])
        engines.append(engine)
        return engine

    install(monkeypatch, tmp_path, create_engine)
    items = ab.candidates()
    engine = {"token_budget": 512, "max_num_seqs": 16, "max_model_len": 1024,
              "gpu_memory_utilization": 0.5}
    control = asyncio.run(ab.run_arm("/models/weights", items, expect_version="0.21.0",
                                     scheduler_class=ab.CONTROL, trace_dir=tmp_path / "control", **engine))
    policy = asyncio.run(ab.run_arm("/models/weights", items, expect_version="0.21.0",
                                    scheduler_class=ab.POLICY, trace_dir=tmp_path / "policy", **engine))
    return control, policy, engines


def test_real_engine_ab_script_passes_when_engine_selection_follows_the_scheduler(tmp_path, monkeypatch):
    control, policy, engines = run_both_arms(tmp_path, monkeypatch)
    # 引擎核心写回的选中记录（经 vllm-engine 后端读回）就是 A/B 脚本的判据来源。
    assert [[item["request_id"] for item in step["admitted"]] for step in control["selection"]] == CONTROL_STEPS
    assert [[item["request_id"] for item in step["admitted"]] for step in policy["selection"]] == POLICY_STEPS
    for step in policy["selection"]:
        for item in step["admitted"]:
            assert item["engine_request_id"] == engines[1].collectors[item["request_id"]].request_id
    assert control["token_lengths"] == {f"r{i}": n for i, n in enumerate(ab.LENGTHS)}
    assert control["scheduler_info"]["class_name"] == ab.CONTROL
    assert policy["scheduler_info"]["class_name"] == ab.POLICY
    passed, checks, info = ab.compare(control, policy, 512)
    assert passed, [c for c in checks if not c["pass"]]
    assert info["compared_requests"] == len(ab.LENGTHS) and info["min_cosine_across_arms"] == pytest.approx(1.0)
    assert all(engine.shutdown_called for engine in engines)  # 每个臂跑完都关闭引擎，把设备让给下一臂
    assert engines[0].control is True and engines[1].control is False


def test_ab_script_fails_when_the_engine_does_not_change_its_selection(tmp_path, monkeypatch):
    control, policy, _ = run_both_arms(tmp_path, monkeypatch, force_control=True)
    passed, checks, _ = ab.compare(control, policy, 512)
    failures = {c["check"] for c in checks if not c["pass"]}
    assert not passed
    # 引擎没有改变选择时，判据必须报出来——证明这个脚本不是空转。
    assert {"[policy] 选中顺序与对照不同", "[policy] 同优先级内按剩余 token 非降序"} <= failures


def synthetic(status="completed", steps=POLICY_STEPS, dim=4, scheduler_class=ab.POLICY,
              priorities=None):
    lengths = {f"r{i}": n for i, n in enumerate(ab.LENGTHS)}
    return {"scheduler_class": scheduler_class, "token_lengths": lengths, "wall_ms": 0.0,
            "priorities": priorities or {rid: 0 for rid in lengths},
            "selection": [{"admitted": [{"request_id": rid, "new_tokens": lengths[rid]} for rid in step]}
                          for step in steps],
            "records": {rid: {"status": status} for rid in lengths},
            "vectors": {rid: [0.1] * dim for rid in lengths} if status == "completed" else {}}


def test_compare_rejects_unfinished_requests_and_budget_violations():
    native = synthetic(steps=CONTROL_STEPS, scheduler_class=ab.CONTROL)
    passed, checks, _ = ab.compare(native, synthetic(status="failed"), 512)
    failures = {c["check"] for c in checks if not c["pass"]}
    assert not passed
    assert {"[FlagScheduler] 全部候选完成", "[FlagScheduler] 向量维度一致且全部为有限数"} <= failures
    overspend = synthetic(steps=[["r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7"]])
    passed, checks, _ = ab.compare(native, overspend, 512)
    failures = {c["check"] for c in checks if not c["pass"]}
    assert not passed and "[FlagScheduler] 每步不超过 token 预算" in failures
