# [AI:BEGIN]
# PA_MCP - 管线阶段顺序 / 阶段超时 / 资金流并发限流 测试
#
# 背景（2026-09-16 事故）：
#   资金流阶段串行 ~50 分钟，而 index_daily / sentiment / sector 排在它后面。
#   任何一次调用方超时（MCP 客户端 / cron 中断）都会让这三个阶段整周轮不到，
#   表现为 index_daily 停在 09-10、sentiment 停在 09-11 —— 看起来像"数据源
#   坏了"，其实是被慢阶段饿死（实测这三个阶段分别只要 2.4s / 1.6s / 几十秒）。
#
# 防线：
#   1. 又快又影响新鲜度的阶段必须排在慢阶段之前；
#   2. 每个阶段有墙钟预算，卡死不再拖死后续阶段；
#   3. 资金流并发化的限流是**全局**的，不能因为并发就提高打向源的请求密度。
# [AI:END]

from __future__ import annotations

import asyncio
import contextlib
import time
from datetime import date

import pandas as pd
import pytest

import pa_mcp.data.sources.eastmoney_adapter as em_mod
from pa_mcp.config import get_settings
from pa_mcp.data.router import DataSourceRouter
from pa_mcp.data.scheduler import DataUpdateScheduler

# 阶段名 → scheduler 上的方法名（名字对不上时测试会立刻炸，防止重命名漏改）
PHASE_METHODS = {
    "1_calendar": "_update_calendar",
    "2_stock_basic": "_update_stock_basic",
    "3_daily_kline": "_update_daily_kline",
    "4_index_daily": "_update_index_daily",
    "5_sentiment": "_update_sentiment",
    "6_sector": "_update_sector",
    "7_minute_kline": "_update_minute_kline",
    "8_financials": "_update_financials",
    "9_capital_flow": "_update_capital_flow",
    "10_dragon_tiger": "_update_dragon_tiger",
    "11_indicators": "_update_indicators",
}
PHASE_ORDER = list(PHASE_METHODS)

# 便宜但决定"数据新不新鲜"的阶段：必须在慢阶段之前
FRESHNESS_CRITICAL = ["4_index_daily", "5_sentiment", "6_sector"]
SLOW_PHASES = ["9_capital_flow", "8_financials", "7_minute_kline"]


class _Recorder:
    """把每个阶段替换成只记名、不干活的协程。"""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def make(self, name: str, delay: float = 0.0):
        async def _f(force_full: bool = False) -> int:
            if delay:
                await asyncio.sleep(delay)
            self.calls.append(name)
            return 0
        return _f


class _FakeStore:
    """只提供 _update_capital_flow 用到的两个方法。"""

    def __init__(self, symbols: list[str]) -> None:
        self.symbols = symbols
        self.written = 0

    def query_df(self, sql: str, params=None) -> pd.DataFrame:
        return pd.DataFrame({"symbol": self.symbols})

    def insert_df(self, table: str, df, mode: str = "append") -> None:
        self.written += len(df)


def _install_recorders(sch: DataUpdateScheduler, rec: _Recorder) -> None:
    for name, method in PHASE_METHODS.items():
        assert hasattr(sch, method), f"方法 {method} 不存在（改名了？）"
        setattr(sch, method, rec.make(name))


# ---- 1. 阶段顺序 ----

@pytest.mark.asyncio
async def test_freshness_critical_phases_run_before_slow_phases():
    """index/sentiment/sector 必须排在资金流等慢阶段之前。"""
    rec = _Recorder()
    sch = DataUpdateScheduler(_FakeStore([]), data_router=DataSourceRouter([]))
    _install_recorders(sch, rec)

    await sch.run(force_full=False)

    assert rec.calls == PHASE_ORDER, f"阶段顺序变了: {rec.calls}"
    for crit in FRESHNESS_CRITICAL:
        for slow in SLOW_PHASES:
            assert rec.calls.index(crit) < rec.calls.index(slow), (
                f"{crit} 必须早于 {slow}")


# ---- 2. 阶段超时 ----

@pytest.mark.asyncio
async def test_hanging_phase_does_not_starve_later_phases(monkeypatch):
    """某阶段卡死 → 按墙钟预算放弃，后续阶段照常执行。"""
    rec = _Recorder()
    sch = DataUpdateScheduler(_FakeStore([]), data_router=DataSourceRouter([]))
    _install_recorders(sch, rec)

    async def _hang(force_full: bool = False) -> int:
        await asyncio.sleep(30)
        return 0

    setattr(sch, "_update_minute_kline", _hang)
    monkeypatch.setattr(DataUpdateScheduler, "_phase_timeout",
                        staticmethod(lambda: 1))
    sch._retry_count = 0

    t0 = time.monotonic()
    report = await sch.run(force_full=False)
    elapsed = time.monotonic() - t0

    assert elapsed < 10, f"卡死阶段应被预算掐断，实际耗时 {elapsed:.1f}s"
    # 卡死阶段之后的都要跑完
    for later in ("8_financials", "9_capital_flow", "10_dragon_tiger",
                  "11_indicators"):
        assert later in rec.calls, f"{later} 被饿死了"
    hung = next(p for p in report.phases if p.phase_name == "7_minute_kline")
    assert hung.error and "墙钟预算" in hung.error, hung.error


@pytest.mark.asyncio
async def test_phase_timeout_disabled_when_zero(monkeypatch):
    """phase_timeout_seconds=0 → 不设预算（长阶段不被误杀）。"""
    monkeypatch.setattr(DataUpdateScheduler, "_phase_timeout",
                        staticmethod(lambda: 0))
    rec = _Recorder()
    sch = DataUpdateScheduler(_FakeStore([]), data_router=DataSourceRouter([]))
    _install_recorders(sch, rec)
    setattr(sch, "_update_minute_kline", rec.make("7_minute_kline", delay=1.5))

    report = await sch.run(force_full=False)

    hung = next(p for p in report.phases if p.phase_name == "7_minute_kline")
    assert not hung.error, "预算为 0 时不该判超时"


# ---- 3. 资金流并发 + 全局限流 ----

class _FakeEastMoney:
    """记录每次请求的时间戳与并发度。"""

    stamps: list[float] = []
    max_inflight = 0
    _inflight = 0

    def __init__(self, timeout: int = 15) -> None:
        self.timeout = timeout
        self.closed = False

    async def get_stock_fund_flow(self, symbol: str, days: int = 20):
        cls = _FakeEastMoney
        cls._inflight += 1
        cls.max_inflight = max(cls.max_inflight, cls._inflight)
        try:
            cls.stamps.append(time.monotonic())
            await asyncio.sleep(0.3)  # 模拟网络耗时
            return pd.DataFrame([{
                "symbol": symbol, "trade_date": date(2026, 9, 16),
                "main_net": 1.0, "small_net": 1.0, "mid_net": 1.0,
                "large_net": 1.0, "super_large_net": 1.0,
            }])
        finally:
            cls._inflight -= 1

    async def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_capital_flow_concurrent_but_globally_throttled(monkeypatch):
    """并发 4 路真实发生，但全局请求密度不超过 1/interval。"""
    _FakeEastMoney.stamps = []
    _FakeEastMoney.max_inflight = 0
    _FakeEastMoney._inflight = 0
    monkeypatch.setattr(em_mod, "EastMoneyAdapter", _FakeEastMoney)

    syms = [f"60{i:04d}" for i in range(8)]
    store = _FakeStore(syms)
    sch = DataUpdateScheduler(store, data_router=DataSourceRouter([]))
    monkeypatch.setattr(sch, "_capital_flow_concurrency", staticmethod(lambda: 4))
    monkeypatch.setattr(sch, "_capital_flow_min_interval",
                        staticmethod(lambda: 0.15))
    monkeypatch.setattr(sch, "_split_pending",
                        lambda *a, **k: (list(syms), 0))
    monkeypatch.setattr(sch, "_to_table_df", lambda df, t: df)
    monkeypatch.setattr(sch, "_df_max_date", lambda *a, **k: None)
    monkeypatch.setattr(sch, "_set_checkpoint", lambda *a, **k: None)

    t0 = time.monotonic()
    updated = await sch._update_capital_flow(force_full=True)
    elapsed = time.monotonic() - t0

    assert updated == len(syms), f"8 只都该拉到，实际 {updated}"
    assert _FakeEastMoney.max_inflight >= 2, (
        f"应真并发（实测 max_inflight={_FakeEastMoney.max_inflight}）")
    stamps = sorted(_FakeEastMoney.stamps)
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    # 全局限流：并发不能把请求密度打上去（容忍 20% 调度抖动）
    assert all(g >= 0.15 * 0.8 for g in gaps), f"限流被并发绕过: {gaps}"
    # 并发确实省时间：串行 8*(0.15+0.3)=3.6s，并发 4 路应明显更短
    assert elapsed < 3.0, f"耗时 {elapsed:.2f}s，并发没生效？"


@pytest.mark.asyncio
async def test_cancelled_phase_leaves_no_orphan_workers(monkeypatch):
    """阶段被掐断（墙钟预算/调用方取消）时 worker 必须被收掉。

    否则它们会变成孤儿任务继续打数据源、往 DuckDB 写 —— store 是单连接，
    孤儿写会和后续 phase 抢连接。
    """
    _FakeEastMoney.stamps = []
    _FakeEastMoney.max_inflight = 0
    _FakeEastMoney._inflight = 0
    monkeypatch.setattr(em_mod, "EastMoneyAdapter", _FakeEastMoney)

    syms = [f"60{i:04d}" for i in range(50)]
    store = _FakeStore(syms)
    sch = DataUpdateScheduler(store, data_router=DataSourceRouter([]))
    monkeypatch.setattr(sch, "_capital_flow_concurrency", staticmethod(lambda: 4))
    monkeypatch.setattr(sch, "_capital_flow_min_interval",
                        staticmethod(lambda: 0.15))
    monkeypatch.setattr(sch, "_split_pending", lambda *a, **k: (list(syms), 0))
    monkeypatch.setattr(sch, "_to_table_df", lambda df, t: df)
    monkeypatch.setattr(sch, "_df_max_date", lambda *a, **k: None)
    monkeypatch.setattr(sch, "_set_checkpoint", lambda *a, **k: None)

    task = asyncio.create_task(sch._update_capital_flow(force_full=True))
    await asyncio.sleep(0.8)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task

    n_at_cancel = len(_FakeEastMoney.stamps)
    assert n_at_cancel > 0, "取消前应已发出请求（否则这个测试是空的）"
    # 若 worker 成了孤儿，这一秒里会继续打源
    await asyncio.sleep(1.0)
    assert len(_FakeEastMoney.stamps) == n_at_cancel, (
        f"孤儿 worker 仍在请求：{n_at_cancel} → {len(_FakeEastMoney.stamps)}")


@pytest.mark.asyncio
async def test_capital_flow_no_pending_returns_zero(monkeypatch):
    """没有待拉标的时直接返回，不启动 worker（避免除零）。"""
    monkeypatch.setattr(em_mod, "EastMoneyAdapter", _FakeEastMoney)
    sch = DataUpdateScheduler(_FakeStore([]), data_router=DataSourceRouter([]))
    monkeypatch.setattr(sch, "_split_pending", lambda *a, **k: ([], 0))
    monkeypatch.setattr(sch, "_incremental_universe", lambda *a, **k: ["600000"])
    assert await sch._update_capital_flow(force_full=False) == 0


# ---- 4. 配置 ----

def test_config_defaults():
    s = get_settings().scheduler
    assert 1 <= s.capital_flow_concurrency <= 12
    assert 0.1 <= s.capital_flow_min_interval <= 5.0
    assert s.phase_timeout_seconds >= 0


def test_concurrency_and_interval_helpers_read_settings():
    assert DataUpdateScheduler._capital_flow_concurrency() == \
        get_settings().scheduler.capital_flow_concurrency
    assert abs(DataUpdateScheduler._capital_flow_min_interval()
               - get_settings().scheduler.capital_flow_min_interval) < 1e-9
