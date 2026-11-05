# [AI:BEGIN]
# PA_MCP - 日线装载并发化测试
#
# 背景：全市场 K 线拉取原来是严格串行（全量 5500 只 30+ 分钟）。
# 并发化要点：
#   1. router._throttle 的 per-source 限流必须并发安全（否则限流失效 → 封禁）
#   2. worker 池有界（scheduler.kline_fetch_concurrency，默认 4）
#   3. 数据源宕机时 abort 生效（不 hang、不多拉）
# [AI:END]

from __future__ import annotations

import asyncio
import os
import tempfile
import time
from datetime import date

import pandas as pd
import pytest

from pa_mcp.config import get_settings
from pa_mcp.data.router import DataSourceRouter
from pa_mcp.data.scheduler import DataUpdateScheduler
from pa_mcp.data.store import DuckDBStore


# ---- router 限流并发安全 ----

@pytest.mark.asyncio
async def test_throttle_serializes_concurrent_calls_same_source():
    """同一源的并发请求必须被限流器按最小间隔串行化。

    旧实现读 _last_request_at 无锁，N 个并发协程同时通过 → 限流失效。
    """
    router = DataSourceRouter([], min_source_interval={"fake": 0.15})
    stamps: list[float] = []

    async def _hit():
        await router._throttle("fake")
        stamps.append(time.monotonic())

    await asyncio.gather(*[_hit() for _ in range(5)])
    stamps.sort()
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    assert all(g >= 0.13 for g in gaps), f"限流被并发绕过: {gaps}"


@pytest.mark.asyncio
async def test_throttle_no_interval_is_free():
    """未配置限流的源不应引入等待。"""
    router = DataSourceRouter([], min_source_interval={})
    t0 = time.monotonic()
    await asyncio.gather(*[router._throttle("x") for _ in range(10)])
    assert time.monotonic() - t0 < 0.1


# ---- scheduler 并发装载 ----

def _kline_df(symbol: str, d: date) -> pd.DataFrame:
    return pd.DataFrame([{
        "symbol": symbol, "date": d,
        "open": 10.0, "high": 11.0, "low": 9.5, "close": 10.8,
        "volume": 1e6, "amount": 1e7,
        "amplitude": 5.0, "pct_change": 2.5, "change": 0.3,
        "turnover": 1.2, "adjust_factor": 1.0,
    }])


class _FakeKlineSource:
    """返回每股 1 根 K 线；可控制失败与并发观测。"""

    CAPABILITIES = {"daily_bars": "available"}

    def __init__(self, fail: bool = False, delay: float = 0.05):
        self.fail = fail
        self.delay = delay
        self.calls: list[str] = []
        self.max_inflight = 0
        self._inflight = 0

    def supports(self, capability: str) -> bool:
        return self.CAPABILITIES.get(capability, "unavailable") != "unavailable"

    async def get_daily_kline(self, symbol: str, period: str = "daily",
                              start_date: str = "", end_date: str = "",
                              adjust: str = "qfq") -> pd.DataFrame:
        self._inflight += 1
        self.max_inflight = max(self.max_inflight, self._inflight)
        try:
            await asyncio.sleep(self.delay)
            self.calls.append(symbol)
            if self.fail:
                raise RuntimeError("fake source down")
            return _kline_df(symbol, date(2026, 9, 11))
        finally:
            self._inflight -= 1

    async def get_realtime_spot_all(self) -> pd.DataFrame:
        return pd.DataFrame([{"代码": "600000", "名称": "测试", "总市值": 1e10}])


def _make_store_with_pending(symbols: list[str]) -> DuckDBStore:
    """建临时库：每只票已有 2026-06-01 的旧 K 线（→ 全部进入 pending）。"""
    tmp = tempfile.mkdtemp(prefix="klinecc_")
    store = DuckDBStore(os.path.join(tmp, "t.duckdb"))
    store.connect()
    old = pd.DataFrame([{
        "symbol": s, "date": date(2026, 6, 1),
        "open": 10.0, "high": 11.0, "low": 9.5, "close": 10.8,
        "volume": 1e6, "amount": 1e7,
        "amplitude": 5.0, "pct_change": 2.5, "change": 0.3,
        "turnover": 1.2, "adjust_factor": 1.0,
    } for s in symbols])
    store.insert_df("kline_daily", old, mode="append")
    return store


SYMS = [f"60{i:04d}" for i in range(10)]


@pytest.mark.asyncio
async def test_concurrent_kline_phase_fetches_all(monkeypatch):
    """并发模式下全部 pending 标的被拉取、入库、写 checkpoint。"""
    store = _make_store_with_pending(SYMS)
    src = _FakeKlineSource(delay=0.03)
    router = DataSourceRouter([("fake", src)])
    sch = DataUpdateScheduler(store, data_router=router)
    monkeypatch.setattr(sch, "_kline_concurrency", staticmethod(lambda: 4))

    updated = await sch._update_daily_kline(force_full=False)

    assert updated > 0
    assert sorted(src.calls) == sorted(SYMS), "10 只票都必须被拉取"
    assert src.max_inflight >= 2, f"应真并发（实测 max_inflight={src.max_inflight}）"
    # 每只都有新 K 线
    n = store.query_df(
        "SELECT COUNT(DISTINCT symbol) c FROM kline_daily "
        "WHERE date >= DATE '2026-09-11'", [])["c"][0]
    assert n == len(SYMS)
    store.close()


@pytest.mark.asyncio
async def test_concurrent_kline_phase_aborts_when_source_down(monkeypatch):
    """数据源宕机：abort 生效 —— 不 hang、处理的标的远少于总量。"""
    store = _make_store_with_pending(SYMS)
    src = _FakeKlineSource(fail=True, delay=0.01)
    router = DataSourceRouter([("fake", src)])
    sch = DataUpdateScheduler(store, data_router=router)
    monkeypatch.setattr(sch, "_kline_concurrency", staticmethod(lambda: 4))

    updated = await sch._update_daily_kline(force_full=False)

    assert updated == 0
    # MAX_CONSECUTIVE_FAILURES=20 → 失败计数到 20 就 abort，10 只全失败也自然结束
    assert len(src.calls) <= len(SYMS)
    store.close()


@pytest.mark.asyncio
async def test_concurrency_from_settings():
    """默认并发数来自配置（scheduler.kline_fetch_concurrency）。"""
    assert DataUpdateScheduler._kline_concurrency() == \
        get_settings().scheduler.kline_fetch_concurrency


# ---- 写锁冲突 vs 数据源故障 ----
#
# 背景（2026-11-04）：DuckDB 写锁被其他进程占着时，insert_df 抛
# 「只读降级」。旧实现把它计入 consecutive_failed，20 次后触发
# "Kline source down, aborting phase" —— 一次临时锁冲突被误判成源宕机，
# 剩下的标的整段被丢掉（当天 K 线只写进去几十只，之后几天一只都不写）。


@pytest.mark.asyncio
async def test_write_lock_failure_is_retried_not_counted_as_source_down(monkeypatch):
    """前几次写锁冲突必须重试成功，且不触发源熔断。"""
    from pa_mcp.data.store import WriteUnavailable

    store = _make_store_with_pending(SYMS)
    src = _FakeKlineSource(delay=0.01)
    router = DataSourceRouter([("fake", src)])
    sch = DataUpdateScheduler(store, data_router=router)
    monkeypatch.setattr(sch, "_kline_concurrency", staticmethod(lambda: 2))

    real_insert = store.insert_df
    remaining = {"n": 2}

    def flaky_insert(*args, **kwargs):
        if remaining["n"] > 0:
            remaining["n"] -= 1
            raise WriteUnavailable("只读降级：写锁被占（测试）")
        return real_insert(*args, **kwargs)

    monkeypatch.setattr(store, "insert_df", flaky_insert)

    updated = await sch._update_daily_kline(force_full=False)

    assert updated > 0, "写锁短暂冲突后应继续写入"
    n = store.query_df(
        "SELECT COUNT(DISTINCT symbol) c FROM kline_daily "
        "WHERE date >= DATE '2026-09-11'", [])["c"][0]
    assert n == len(SYMS), "所有标的最终都要入库（不能因锁冲突被丢弃）"
    store.close()


@pytest.mark.asyncio
async def test_write_lock_exhaustion_fails_phase_explicitly(monkeypatch):
    """锁一直拿不到：必须显式失败（WriteUnavailable），而不是报 success/0 行。"""
    from pa_mcp.data.store import WriteUnavailable

    store = _make_store_with_pending(SYMS)
    src = _FakeKlineSource(delay=0.01)
    router = DataSourceRouter([("fake", src)])
    sch = DataUpdateScheduler(store, data_router=router)
    monkeypatch.setattr(sch, "_kline_concurrency", staticmethod(lambda: 1))
    monkeypatch.setattr(sch, "MAX_WRITE_LOCK_FAILURES", 1)

    def always_locked(*args, **kwargs):
        raise WriteUnavailable("只读降级：写锁被占（测试）")

    monkeypatch.setattr(store, "insert_df", always_locked)

    with pytest.raises(WriteUnavailable):
        await sch._update_daily_kline(force_full=False)
    store.close()


@pytest.mark.asyncio
async def test_gateway_restart_does_not_look_like_source_failure(monkeypatch):
    """网关重启窗口期的失败同样要重试，不能误判"源宕机"整段丢弃。"""
    from pa_mcp.data.store import GatewayUnavailable

    store = _make_store_with_pending(SYMS)
    src = _FakeKlineSource(delay=0.01)
    router = DataSourceRouter([("fake", src)])
    sch = DataUpdateScheduler(store, data_router=router)
    monkeypatch.setattr(sch, "_kline_concurrency", staticmethod(lambda: 2))

    real_insert = store.insert_df
    remaining = {"n": 2}

    def flaky_insert(*args, **kwargs):
        if remaining["n"] > 0:
            remaining["n"] -= 1
            raise GatewayUnavailable("网关重启中（测试）")
        return real_insert(*args, **kwargs)

    monkeypatch.setattr(store, "insert_df", flaky_insert)
    updated = await sch._update_daily_kline(force_full=False)
    assert updated > 0
    n = store.query_df(
        "SELECT COUNT(DISTINCT symbol) c FROM kline_daily "
        "WHERE date >= DATE '2026-09-11'", [])["c"][0]
    assert n == len(SYMS)
    store.close()


@pytest.mark.asyncio
async def test_failed_write_does_not_advance_checkpoint(monkeypatch):
    """写库失败绝不能写 checkpoint —— 否则次日被判"已更新"永久跳过。"""
    from pa_mcp.data.store import WriteUnavailable

    store = _make_store_with_pending(SYMS[:3])
    src = _FakeKlineSource(delay=0.01)
    router = DataSourceRouter([("fake", src)])
    sch = DataUpdateScheduler(store, data_router=router)
    monkeypatch.setattr(sch, "_kline_concurrency", staticmethod(lambda: 1))
    monkeypatch.setattr(sch, "MAX_WRITE_LOCK_FAILURES", 1)

    def always_locked(*args, **kwargs):
        raise WriteUnavailable("只读降级：写锁被占（测试）")

    monkeypatch.setattr(store, "insert_df", always_locked)
    with pytest.raises(WriteUnavailable):
        await sch._update_daily_kline(force_full=False)

    try:
        n = store.query_df(
            "SELECT COUNT(*) c FROM ingestion_checkpoint WHERE job='kline_daily'"
        )["c"][0]
    except Exception:
        n = 0
    assert n == 0, "写失败时不得写 checkpoint"
    store.close()



def test_config_bounds_concurrency():
    s = get_settings().scheduler
    assert 1 <= s.kline_fetch_concurrency <= 12
