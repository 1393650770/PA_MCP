# [AI:BEGIN]
# PA_MCP - 免费实时行情 / 监控规则测试
#
# 数据源都是网页前端接口，**必须能离线验证解析与降级**（否则线上改版时
# 单元测试会全红，或者更糟：静默返回空数据）。这里用 httpx.MockTransport
# 固定住三家的返回格式。
# [AI:END]

from __future__ import annotations

import json
from datetime import datetime, timedelta

import httpx
import pytest

from pa_mcp.data import realtime_monitor as mon
from pa_mcp.data.sources.realtime_adapter import (
    RealtimeQuoteAdapter, market_session, normalize_symbol)


# ---- 代码归一化 ----

class TestNormalize:
    @pytest.mark.parametrize("raw,symbol,market,kind,secid", [
        ("600519", "600519", "cn", "stock", "1.600519"),
        ("sh600519", "600519", "cn", "stock", "1.600519"),
        ("600519.SH", "600519", "cn", "stock", "1.600519"),
        ("000001", "000001", "cn", "stock", "0.000001"),   # 平安银行
        ("sh000001", "000001", "cn", "index", "1.000001"),  # 上证指数
        ("sz399001", "399001", "cn", "index", "0.399001"),
        ("510300", "510300", "cn", "etf", "1.510300"),
        ("920002", "920002", "cn", "stock", "0.920002"),
        ("hk00700", "00700", "hk", "stock", "116.00700"),
        ("AAPL", "AAPL", "us", "stock", "105.AAPL"),
        ("usAAPL", "AAPL", "us", "stock", "105.AAPL"),
        ("AAPL.US", "AAPL", "us", "stock", "105.AAPL"),
        ("AAPL.O", "AAPL", "us", "stock", "105.AAPL"),
        ("DJIA", "DJIA", "us", "index", "100.DJIA"),
        ("SPX", "SPX", "us", "index", "100.SPX"),
    ])
    def test_forms(self, raw, symbol, market, kind, secid):
        ref = normalize_symbol(raw)
        assert ref is not None, raw
        assert (ref.symbol, ref.market, ref.kind) == (symbol, market, kind)
        assert ref.em_secids[0] == secid

    def test_us_stock_tries_multiple_exchanges(self):
        """美股交易所未知时必须留多个候选（AAPL=105, BABA=106）。"""
        assert normalize_symbol("BABA").em_secids == ["105.BABA", "106.BABA",
                                                     "107.BABA"]

    def test_invalid_returns_none(self):
        assert normalize_symbol("XYZ123") is None
        assert normalize_symbol("") is None

    def test_session_labels(self):
        assert market_session("cn") in ("open", "closed", "auction")
        assert market_session("us") in ("open", "closed")


# ---- 三源解析与降级 ----

_EM_PAYLOAD = {"data": {"total": 2, "diff": [
    {"f2": 1452.0, "f3": 0.38, "f4": 5.56, "f5": 46712, "f6": 6.75e9,
     "f8": 0.37, "f9": 21.12, "f12": "600519", "f13": 1, "f14": "贵州茅台",
     "f15": 1466.0, "f16": 1430.0, "f17": 1446.7, "f18": 1446.44,
     "f20": 1.8e12, "f21": 1.8e12, "f23": 6.69},
    {"f2": 53110.53, "f3": -0.46, "f12": "DJIA", "f13": 100, "f14": "道琼斯"},
]}}

_TENCENT_TEXT = (
    'v_usAAPL="200~苹果~AAPL.OQ~353.53~349.51~353.89~8477222~0~0~0~0~0~0~'
    '0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~~2026-11-05 09:50:20~4.02~1.15~'
    '355.38~350.83~USD~8477222~2993882969~0.06~39.37~~39.37~~1.30~'
    '51343.5~51375.6~Apple Inc.~8.98~355.38~242.76~0~45.83~0.30";'
)

_SINA_TEXT = (
    'var hq_str_sh600519="贵州茅台,1446.700,1446.440,1452.000,1466.000,'
    '1430.000,1451.500,1452.000,4671220,6752970915.000,100,1451.500,'
    '2026-11-05,15:34:59,00";\n'
)


def _factory(handler):
    return lambda: httpx.AsyncClient(
        transport=httpx.MockTransport(handler), timeout=5.0)


@pytest.mark.asyncio
async def test_eastmoney_parses_cn_and_us_index():
    def handler(request: httpx.Request) -> httpx.Response:
        assert "ulist.np" in str(request.url)
        return httpx.Response(200, json=_EM_PAYLOAD)

    ad = RealtimeQuoteAdapter(client_factory=_factory(handler))
    res = await ad.get_quotes(["600519", "DJIA"])
    by = {q["symbol"]: q for q in res["quotes"]}
    assert by["600519"]["price"] == 1452.0
    assert by["600519"]["currency"] == "CNY"
    assert by["600519"]["pe"] == 21.12
    assert by["DJIA"]["market"] == "us"       # f13=100 必须当美股指数
    assert by["DJIA"]["currency"] == "USD"
    assert by["DJIA"]["name"] == "道琼斯"


@pytest.mark.asyncio
async def test_eastmoney_realtime_host_fallback(monkeypatch):
    """主域名断连时换镜像，不直接把整条主源判失败。"""
    import pa_mcp.data.sources.realtime_adapter as ra

    monkeypatch.setattr(ra, "_em_realtime_host_index", 0)
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host or ""
        seen.append(host)
        if host == "push2.eastmoney.com":
            raise httpx.ConnectError(
                "Server disconnected without sending a response.",
                request=request,
            )
        return httpx.Response(200, json=_EM_PAYLOAD)

    ad = RealtimeQuoteAdapter(client_factory=_factory(handler))
    res = await ad.get_quotes(["600519"])
    assert "push2delay.eastmoney.com" in seen
    assert res["source"] == "eastmoney"
    assert res["quotes"][0]["price"] == 1452.0
    # 成功镜像置顶，下次不再先撞已断连的域名
    assert ra._em_realtime_host_index == 1


@pytest.mark.asyncio
async def test_falls_back_to_tencent_when_eastmoney_missing():
    """东财缺标的 → 腾讯补齐（GBK 解码 + 美股字段布局）。"""
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "eastmoney" in url:
            return httpx.Response(200, json={"data": None})
        if "qt.gtimg.cn" in url:
            return httpx.Response(200, content=_TENCENT_TEXT.encode("gbk"))
        return httpx.Response(404)

    ad = RealtimeQuoteAdapter(client_factory=_factory(handler))
    res = await ad.get_quotes(["AAPL"])
    assert res["missing"] == []
    q = res["quotes"][0]
    assert q["source"] == "tencent"
    assert q["price"] == 353.53
    assert q["change_pct"] == 1.15
    assert q["currency"] == "USD"


@pytest.mark.asyncio
async def test_falls_back_to_sina_last():
    """东财/腾讯都失败 → 新浪兜底，并自行算涨跌幅。"""
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "eastmoney" in url:
            return httpx.Response(500)
        if "gtimg" in url:
            return httpx.Response(500)
        return httpx.Response(200, content=_SINA_TEXT.encode("gbk"))

    ad = RealtimeQuoteAdapter(client_factory=_factory(handler))
    res = await ad.get_quotes(["600519"])
    q = res["quotes"][0]
    assert q["source"] == "sina"
    assert q["price"] == 1452.0
    assert q["change"] == pytest.approx(5.56, abs=0.01)
    assert q["change_pct"] == pytest.approx(0.38, abs=0.01)


@pytest.mark.asyncio
async def test_unknown_symbol_reported_as_missing():
    ad = RealtimeQuoteAdapter(
        client_factory=_factory(lambda r: httpx.Response(200, json={})))
    res = await ad.get_quotes(["XYZ123"])
    assert res["quotes"] == []
    assert res["missing"] == ["XYZ123"]


# ---- 监控规则 ----

@pytest.fixture
def watch_file(tmp_path, monkeypatch):
    path = tmp_path / "realtime_watch.json"
    monkeypatch.setattr(mon, "_path", lambda: path)
    yield path
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def _q(symbol, market, price, pct, name="测试"):
    return {"symbol": symbol, "market": market, "name": name,
            "price": price, "change_pct": pct, "source": "test",
            "ts": "2026-11-05 10:00:00"}


class TestMonitorRules:
    def test_pct_threshold_triggers(self, watch_file):
        ref = normalize_symbol("600519")
        mon.add([ref], pct_threshold=3.0)
        res = mon.check([_q("600519", "cn", 100.0, 3.5)])
        assert res["has_alert"] is True
        assert "涨幅" in res["triggered"][0]["reason"]

    def test_below_threshold_silent(self, watch_file):
        mon.add([normalize_symbol("600519")], pct_threshold=3.0)
        assert mon.check([_q("600519", "cn", 100.0, 1.2)])["has_alert"] is False

    def test_price_breakout(self, watch_file):
        mon.add([normalize_symbol("600519")], pct_threshold=50.0,
                price_above=1500.0)
        res = mon.check([_q("600519", "cn", 1502.0, 0.5)])
        assert res["has_alert"] is True
        assert "上破" in res["triggered"][0]["reason"]

    def test_price_breakdown(self, watch_file):
        mon.add([normalize_symbol("AAPL")], pct_threshold=50.0,
                price_below=300.0)
        res = mon.check([_q("AAPL", "us", 299.0, -0.2)])
        assert res["has_alert"] is True
        assert "下破" in res["triggered"][0]["reason"]

    def test_cooldown_suppresses_repeat(self, watch_file):
        mon.add([normalize_symbol("600519")], pct_threshold=1.0,
                cooldown_minutes=30)
        first = mon.check([_q("600519", "cn", 100.0, 2.0)])
        second = mon.check([_q("600519", "cn", 101.0, 2.5)])
        assert first["has_alert"] is True
        assert second["has_alert"] is False
        assert second["cooling_down"] == 1

    def test_cooldown_expires(self, watch_file):
        mon.add([normalize_symbol("600519")], pct_threshold=1.0,
                cooldown_minutes=5)
        t0 = datetime(2026, 11, 5, 10, 0, 0)
        assert mon.check([_q("600519", "cn", 100.0, 2.0)], now=t0)["has_alert"]
        later = t0 + timedelta(minutes=6)
        assert mon.check([_q("600519", "cn", 100.0, 2.0)], now=later)["has_alert"]

    def test_remove_and_clear(self, watch_file):
        mon.add([normalize_symbol("600519"), normalize_symbol("AAPL")])
        assert mon.list_items()["total"] == 2
        assert mon.remove([normalize_symbol("AAPL")])["removed"] == ["us:AAPL"]
        assert mon.list_items()["total"] == 1
        mon.clear()
        assert mon.list_items()["total"] == 0

    def test_missing_quote_reported(self, watch_file):
        mon.add([normalize_symbol("600519")])
        res = mon.check([], missing=["600519"])
        assert res["checked"] == 1
        assert "cn:600519" in res["missing"]

    def test_persisted_as_json(self, watch_file):
        mon.add([normalize_symbol("600519")], pct_threshold=2.5)
        data = json.loads(watch_file.read_text(encoding="utf-8"))
        assert data["items"]["cn:600519"]["pct_threshold"] == 2.5
        assert data["items"]["cn:600519"]["raw"] == "600519"
