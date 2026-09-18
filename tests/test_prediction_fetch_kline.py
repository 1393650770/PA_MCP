# [AI:BEGIN]
# PA_MCP - 预测回填取行情必须「本地库优先」
#
# 事故：`_fetch_kline` 原来是"外部回调优先"，而 server.evaluate_predictions
# 传进来的回调是 `_get_kline_fallback`（多源 router，纯网络）。于是回填 66 条
# pending 时要为 35 只票**各跑一次网络拉取** —— 东财被限流时每只还要跑完整
# 降级链，几十次调用必然把 MCP 客户端拖到超时，结果一条都回填不了
# （pending 从 2026-08-16 一直挂到 09-19）。而这些标的本地库里本来就有全量日线。
# [AI:END]

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import pytest

from pa_mcp.agent.prediction import PredictionService


class _FakeStore:
    """只提供 _fetch_kline 用到的 query_df。"""

    def __init__(self, rows: int) -> None:
        self.rows = rows
        self.queries: list[str] = []

    def query_df(self, sql: str, params=None):
        self.queries.append(sql)
        if self.rows <= 0:
            return pd.DataFrame()
        return pd.DataFrame([{
            "date": date(2026, 9, 1) + timedelta(days=i),
            "open": 10.0, "high": 11.0, "low": 9.5,
            "close": 10.0 + i * 0.1, "volume": 1e6,
        } for i in range(self.rows)])


def _provider(calls: list[str], df: pd.DataFrame | None = None):
    """记录被调用的 symbol。"""

    async def _p(symbol: str):
        calls.append(symbol)
        return df

    return _p


@pytest.mark.asyncio
async def test_local_kline_preferred_over_network():
    """本地库数据足够时不该走网络 —— 这是回填不再超时的关键。"""
    store = _FakeStore(rows=60)
    calls: list[str] = []
    svc = PredictionService()

    df = await svc._fetch_kline("600000", store, _provider(calls))

    assert df is not None and len(df) == 60
    assert calls == [], f"本地已有全量日线，不该再打网络: {calls}"


@pytest.mark.asyncio
async def test_network_used_when_local_missing():
    """本地没有该标的时才走网络。"""
    store = _FakeStore(rows=0)
    calls: list[str] = []
    net = pd.DataFrame([{
        "date": date(2026, 9, 1), "open": 10.0, "high": 11.0, "low": 9.5,
        "close": 10.5, "volume": 1e6,
    }])
    svc = PredictionService()

    df = await svc._fetch_kline("600000", store, _provider(calls, net))

    assert df is not None and not df.empty
    assert calls == ["600000"]


@pytest.mark.asyncio
async def test_falls_back_to_local_when_network_empty():
    """网络拉空但本地有（哪怕行数不足）时，不能返回 None。"""
    store = _FakeStore(rows=5)  # 少于 MIN_LOCAL_ROWS
    calls: list[str] = []
    svc = PredictionService()

    df = await svc._fetch_kline("600000", store,
                                _provider(calls, pd.DataFrame()))

    assert calls == ["600000"]
    assert df is not None and len(df) == 5


@pytest.mark.asyncio
async def test_returns_none_when_nothing_available():
    store = _FakeStore(rows=0)
    svc = PredictionService()
    df = await svc._fetch_kline("600000", store,
                                _provider([], pd.DataFrame()))
    assert df is None


def test_min_local_rows_threshold():
    assert PredictionService.MIN_LOCAL_ROWS >= 1
