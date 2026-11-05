# [AI:BEGIN]
# PA_MCP - "应到达交易日"不能只依赖库内 trade_calendar
#
# 事故（2026-09-17/18）：trade_calendar 表本身是 pipeline 写的。机器休眠后
# openclaw 把十几个任务在同一秒补跑 → 各起一个 MCP Server 抢同一把 DuckDB
# 排他写锁 → 大部分降级只读 → 日历表**冻结在 09-16**。而 _target_trade_date()
# 又拿这张表当基准，于是：
#   目标日停更 → 所有 phase 判定 "last_date >= target" 直接跳过 → 0 行
#   → data_freshness_check() 拿同一个日期做基准 → 报 fresh=true
# 两个交易日没入库，而所有自查都显示"一切正常"。
#
# 防线：目标日以**代码内日历**（不依赖 DB）为下限，库内日历更晚才取库内。
# [AI:END]

from __future__ import annotations

import os
import tempfile
from datetime import date, datetime, timedelta

import pandas as pd
import pytest

from pa_mcp.backtest.calendar import AShareTradeCalendar, get_calendar
from pa_mcp.data.scheduler import DataUpdateScheduler
from pa_mcp.data.store import DuckDBStore


def _store_with_calendar(max_d: date | None) -> DuckDBStore:
    """建临时库，trade_calendar 只覆盖到 max_d（None = 空表）。"""
    tmp = tempfile.mkdtemp(prefix="targetdate_")
    store = DuckDBStore(os.path.join(tmp, "t.duckdb"))
    store.connect()
    if max_d is not None:
        cal = get_calendar()
        rows = []
        d = max_d - timedelta(days=40)
        while d <= max_d:
            rows.append({
                "date": d,
                "is_trading_day": cal.is_trading_day(d),
                "week_day": d.weekday(),
                "holiday_name": "",
            })
            d += timedelta(days=1)
        store.insert_df("trade_calendar", pd.DataFrame(rows), mode="replace")
    return store


def _target(store: DuckDBStore) -> date:
    return DataUpdateScheduler(store)._target_trade_date()


def _anchor() -> date:
    """实现的口径：15:00 后才把今天算作「已收盘」，凌晨算上一交易日。

    测试断言必须用同一个 anchor，别直接 date.today() —— 否则跨过午夜
    再跑就会莫名其妙变红（实测 2026-11-05 00:48 两个用例因此失败）。
    """
    today = datetime.now().date()
    return today if datetime.now().hour >= 15 else today - timedelta(days=1)


# ---- 代码内日历 ----

def test_latest_trading_day_is_inclusive():
    """latest_trading_day 口径是 <=（含当天），与 prev_trading_day 的严格 < 不同。"""
    cal = AShareTradeCalendar()
    friday = date(2026, 9, 18)          # 周五
    saturday = date(2026, 9, 19)        # 周六
    assert cal.is_trading_day(friday)
    assert not cal.is_trading_day(saturday)
    # 传周五 → 就是周五（prev_trading_day 会退回周四）
    assert cal.latest_trading_day(friday) == friday
    # 传周六 → 退回周五
    assert cal.latest_trading_day(saturday) == friday


def test_latest_trading_day_skips_holiday():
    cal = AShareTradeCalendar()
    # 2026-10-01 是国庆假期
    assert not cal.is_trading_day(date(2026, 10, 1))
    d = cal.latest_trading_day(date(2026, 10, 1))
    assert cal.is_trading_day(d)
    assert d < date(2026, 10, 1)


# ---- 目标交易日不被冻结的日历带偏 ----

def test_target_not_frozen_when_calendar_stale():
    """库内日历冻结在 30 天前 → 目标日仍应是最近交易日，而不是跟着冻结。"""
    frozen = date.today() - timedelta(days=30)
    store = _store_with_calendar(frozen)
    try:
        t = _target(store)
        assert t > frozen, (
            f"目标日被冻结的日历带偏了：{t}（表内最新 {frozen}）")
        # 且不落后于"最近一个已收盘交易日"（凌晨不算今天）
        assert t >= get_calendar().latest_trading_day(_anchor())
    finally:
        store.close()


def test_target_not_frozen_when_calendar_empty():
    """库内日历完全为空 → 同样不能崩、不能返回远古日期。"""
    store = _store_with_calendar(None)
    try:
        t = _target(store)
        assert isinstance(t, date)
        assert t <= date.today()
        assert t > date.today() - timedelta(days=10), f"目标日异常: {t}"
    finally:
        store.close()


def test_target_never_in_future():
    store = _store_with_calendar(date.today() + timedelta(days=15))
    try:
        t = _target(store)
        assert t <= date.today(), f"目标日跑到了未来: {t}"
    finally:
        store.close()


def test_target_uses_later_of_code_and_table_calendar():
    """库内日历更新时以库内为准（取更晚的那个）。"""
    today = date.today()
    store = _store_with_calendar(today)
    try:
        t = _target(store)
        # 库内日历虽写到 today，但查询带 `date <= anchor`：凌晨 anchor 是
        # 上一交易日，所以库内可用上限也是 latest_trading_day(anchor)。
        expected = get_calendar().latest_trading_day(_anchor())
        assert t == expected, f"{t} != {expected}"
    finally:
        store.close()
