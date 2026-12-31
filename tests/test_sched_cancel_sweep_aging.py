"""取消、超期收割与 aging 的边界行为测试（决策核心层，v0.2.0）。

覆盖：
- cancel：未派发移除、未知/已派发返回 False、strict 去重下重提交仍算重复；
- sweep_expired：只收割已过期请求、None deadline 永不收割、收割后队列一致；
- next_wakeup：deadline 参与唤醒计算；
- aging：有效优先级改变消费序、封顶生效、缺省关闭时行为与历史一致；
- aging 参数校验：slope/max_boost 的组合约束。
"""
import pytest

from dynamic_batching import BatchCoordinator
from dynamic_batching.errors import DuplicateRequestError, PolicyValidationError
from dynamic_batching.types import BatchPolicy
from helpers import ManualClock, make_policy, make_request


def coordinator(policy=None, clock=None, **kwargs):
    return BatchCoordinator(
        policies=[policy or make_policy()], clock=clock or (lambda: 0), **kwargs
    )


class TestCancel:
    def test_cancel_queued_request_removes_it(self):
        clock = ManualClock()
        node = coordinator(clock=clock)
        node.submit(make_request("r1", 64, arrival=0))
        assert node.cancel("r1") is True
        assert node.pending_count == 0
        assert node.poll_ready(clock()) == []
        assert node.flush() == []

    def test_cancel_unknown_or_dispatched_returns_false(self):
        clock = ManualClock()
        node = coordinator(clock=clock)
        assert node.cancel("ghost") is False
        node.submit(make_request("r1", 64, arrival=0))
        clock.advance_ms(100)  # 越过等待窗口，wait_limit 派发
        node.poll_ready(clock())
        assert node.cancel("r1") is False

    def test_cancel_does_not_disturb_same_batch_candidates(self):
        clock = ManualClock()
        node = coordinator(clock=clock)
        node.submit(make_request("r1", 64, arrival=0))
        node.submit(make_request("r2", 64, arrival=1))
        assert node.cancel("r1") is True
        clock.advance_ms(100)
        plans = node.poll_ready(clock())
        assert [p.request_ids for p in plans] == [("r2",)]

    def test_cancelled_id_stays_seen_in_strict_mode(self):
        clock = ManualClock()
        node = coordinator(clock=clock)  # strict 默认开启
        node.submit(make_request("r1", 64, arrival=0))
        node.cancel("r1")
        with pytest.raises(DuplicateRequestError):
            node.submit(make_request("r1", 64, arrival=5))
        lax = coordinator(clock=clock, strict_duplicate_detection=False)
        lax.submit(make_request("r1", 64, arrival=0))
        lax.cancel("r1")
        lax.submit(make_request("r1", 64, arrival=5))  # 非严格模式可重用 ID


class TestSweepExpired:
    def test_sweep_only_collects_expired_entries(self):
        clock = ManualClock()
        node = coordinator(clock=clock)
        base = clock()
        node.submit(make_request("keep-none", 64, arrival=0))
        node.submit(make_request("keep-future", 64, arrival=1,
                                 deadline_mono_ns=base + 10_000_000))
        node.submit(make_request("doomed", 64, arrival=2,
                                 deadline_mono_ns=base + 1_000_000))
        clock.advance_ms(5)  # 只超过 doomed 的 deadline
        assert node.sweep_expired(clock()) == ["doomed"]
        assert node.pending_count == 2
        clock.advance_ms(100)
        plans = node.poll_ready(clock())
        assert set(plans[0].request_ids) == {"keep-none", "keep-future"}
        assert node.sweep_expired(clock()) == []

    def test_sweep_keeps_group_bookkeeping_consistent(self):
        clock = ManualClock()
        node = coordinator(clock=clock, strict_duplicate_detection=False)
        base = clock()
        node.submit(make_request("a", 64, arrival=0, deadline_mono_ns=base + 1))
        node.submit(make_request("b", 65, arrival=1, deadline_mono_ns=base + 1))
        clock.advance_ms(1)
        assert sorted(node.sweep_expired(clock())) == ["a", "b"]
        assert node.pending_count == 0
        # 队列清空后同 ID 组可正常重建（组级清理生效）
        node.submit(make_request("a", 64, arrival=10))
        clock.advance_ms(100)
        assert node.poll_ready(clock())[0].request_ids == ("a",)

    def test_wakeup_considers_earliest_deadline(self):
        clock = ManualClock()
        node = coordinator(clock=clock)  # max_wait_ms=50（helpers 默认）
        base = clock()
        node.submit(make_request("r", 64, arrival=base, deadline_mono_ns=base + 5_000_000))
        assert node.next_wakeup_mono_ns() == base + 5_000_000
        node.submit(make_request("s", 64, arrival=base))
        assert node.next_wakeup_mono_ns() == base + 5_000_000  # 仍由 deadline 主导


class TestAging:
    """aging 测试统一用 0 起点时钟，arrival 与时刻同基准，便于推算有效优先级。"""

    def policy(self, **aging):
        return make_policy(max_batch_size=1, **aging)

    def test_aged_low_priority_overtakes_fresh_high_priority(self):
        clock = ManualClock(start_ns=0)
        node = coordinator(self.policy(aging_slope_ms=10.0, aging_max_boost=10), clock=clock)
        node.submit(make_request("low", 64, arrival=0, priority=0))
        node.submit(make_request("high", 64, arrival=90_000_000, priority=5))
        # t=100ms：low 有效优先级 0+10=10；high 5+min(10ms/10ms,10)=6
        clock.advance_ms(100)
        assert node.poll_ready(clock())[0].request_ids == ("low",)

    def test_aging_disabled_keeps_priority_order(self):
        clock = ManualClock(start_ns=0)
        node = coordinator(self.policy(), clock=clock)
        node.submit(make_request("low", 64, arrival=0, priority=0))
        node.submit(make_request("high", 64, arrival=90_000_000, priority=5))
        clock.advance_ms(100)
        assert node.poll_ready(clock())[0].request_ids == ("high",)

    def test_boost_is_capped(self):
        policy = self.policy(aging_slope_ms=10.0, aging_max_boost=3)
        assert policy.effective_priority(0, 0, 10_000_000_000) == 3  # 1000s 仍封顶 3
        assert policy.effective_priority(0, 0, 25_000_000) == 2

    def test_aging_never_breaks_wait_limit_or_budgets(self):
        clock = ManualClock(start_ns=0)
        node = coordinator(
            make_policy(max_batch_size=2, max_total_tokens=128, aging_slope_ms=10.0,
                        aging_max_boost=10),
            clock=clock,
        )
        node.submit(make_request("a", 64, arrival=0, priority=0))
        node.submit(make_request("b", 64, arrival=0, priority=9))
        clock.advance_ms(100)
        plan = node.poll_ready(clock())[0]
        assert set(plan.request_ids) == {"a", "b"}  # 硬预算内全收，aging 不裁剪


class TestAgingValidation:
    def test_boost_requires_slope(self):
        with pytest.raises(PolicyValidationError, match="同时设置"):
            BatchPolicy(model_id="m", policy_version="v", bucket_upper_bounds=(64,),
                        max_batch_size=2, max_total_tokens=128, max_wait_ms=10.0,
                        aging_max_boost=2)

    def test_slope_must_be_positive(self):
        with pytest.raises(PolicyValidationError, match="aging_slope_ms"):
            BatchPolicy(model_id="m", policy_version="v", bucket_upper_bounds=(64,),
                        max_batch_size=2, max_total_tokens=128, max_wait_ms=10.0,
                        aging_slope_ms=0)

    def test_disabled_aging_returns_raw_priority(self):
        policy = make_policy(aging_slope_ms=10.0, aging_max_boost=0)
        assert policy.effective_priority(7, 0, 10_000_000_000) == 7
        assert make_policy().effective_priority(7, 0, 10_000_000_000) == 7
