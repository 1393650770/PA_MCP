# [AI:BEGIN]
# PA_MCP - 免费实时行情（A 股 / 美股 / 港股 / 指数）
#
# 选型依据（2026-11 实测）：
#   · 东财 push2 `ulist.np`：一次请求批量返回，秒级，免 Key，字段统一，
#     同时覆盖沪深/北交所/港股/美股/指数 —— 作为主源。
#     美股 secid 前缀必须按交易所探测：105=NASDAQ、106=NYSE、107=AMEX
#     （AAPL 在 105、BABA 在 106，写错就返回空）。
#   · 腾讯 qt.gtimg.cn：免 Key、实时、支持 usAAPL/hk00700，作备用。
#   · 新浪 hq.sinajs.cn：必须带 Referer（否则 403）、GBK，作兜底。
#
# 这三家都是网页前端接口，没有 SLA、随时可能改版/限流，所以**必须多源降级**，
# 并且沿用项目"每源最小间隔"的口径，不做高频轮询。
# [AI:END]

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, time as dtime
from typing import Any, Optional

import httpx
import structlog

logger = structlog.get_logger(__name__)

# 一次请求最多带多少只：东财/腾讯都吃得住，但再大响应会变慢
MAX_SYMBOLS = 50
# 全局最小请求间隔（秒）—— 免费接口被打急了会封 IP
MIN_REQUEST_INTERVAL = 0.25

_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                   "AppleWebKit/537.36 (KHTML, like Gecko) "
                   "Chrome/148.0.0.0 Safari/537.36"),
    "Referer": "https://quote.eastmoney.com/",
}

# 美股指数（东财 secid）。注意 f13=100 表示海外指数，不是 A 股。
_US_INDEX = {
    "DJIA": ("100.DJIA", "道琼斯"),
    "DJI": ("100.DJIA", "道琼斯"),
    "NDX": ("100.NDX", "纳斯达克100"),
    "SPX": ("100.SPX", "标普500"),
    "GSPC": ("100.SPX", "标普500"),
    # 东财没有纳斯达克综合（IXIC）的 secid，交给腾讯 usIXIC 兜底
    "IXIC": ("", "纳斯达克综合"),
}
# 东财美股交易所前缀（顺序 = 探测顺序：NASDAQ 标的最多）
_US_EXCHANGES = (105, 106, 107)

# 东财实时域有多个镜像。实测同一网络下任一域名都可能突然
# "Server disconnected without sending a response"（HTTP 层直接断连），
# 单点会让整个主源失效。成功过的域名置顶，避免每次都从头试。
_EM_REALTIME_HOSTS = (
    "push2.eastmoney.com",
    "push2delay.eastmoney.com",
    "1.push2.eastmoney.com",
    "7.push2.eastmoney.com",
    "82.push2.eastmoney.com",
)
_em_realtime_host_index = 0

_last_request_at = 0.0
_throttle_lock = asyncio.Lock()


def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


async def _throttle() -> None:
    global _last_request_at
    async with _throttle_lock:
        gap = time.monotonic() - _last_request_at
        if gap < MIN_REQUEST_INTERVAL:
            await asyncio.sleep(MIN_REQUEST_INTERVAL - gap)
        _last_request_at = time.monotonic()


def _num(value: Any) -> Optional[float]:
    """把东财的 '-' / '' / None 统一成 None，其余转 float。"""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace("%", "").replace(",", "")
    if text in ("", "-", "--", "None", "null"):
        return None
    try:
        return float(text)
    except ValueError:
        return None


@dataclass
class SymbolRef:
    """一个标的的归一化结果（各源代码 + 市场）。"""

    raw: str
    symbol: str                 # 600519 / AAPL / 00700
    market: str                 # cn / us / hk
    kind: str                   # stock / index / etf
    em_secids: list[str] = field(default_factory=list)   # 候选（美股多个）
    tencent: str = ""
    sina: str = ""


def _guess_cn_kind(symbol: str, prefix: str) -> str:
    if prefix == "sh" and symbol in {"000001", "000300", "000905", "000016",
                                     "000688", "000852", "000010", "000015"}:
        return "index"
    if prefix == "sz" and symbol.startswith("399"):
        return "index"
    if prefix == "sh" and symbol.startswith("5"):
        return "etf"
    if prefix == "sz" and symbol.startswith("1"):
        return "etf"
    return "stock"


def normalize_symbol(raw: str) -> Optional[SymbolRef]:
    """把各种写法统一成 (symbol, market, 各源代码)。

    支持：
      600519 / sh600519 / 600519.SH / SH600519      → A 股
      000001 / sz000001（裸 000001 = 平安银行）      → A 股
      920002 / bj920002                              → 北交所
      00700 / hk00700 / 00700.HK                     → 港股
      AAPL / usAAPL / AAPL.US / AAPL.O               → 美股
      DJIA / NDX / SPX / IXIC                        → 美股指数
    """
    text = str(raw or "").strip().upper().replace(" ", "")
    if not text:
        return None

    # 统一分隔符：600519.SH → SH.600519；AAPL.US / AAPL.O → US.AAPL
    if "." in text and not text.startswith(("SH.", "SZ.", "BJ.", "HK.", "US.")):
        left, _, right = text.partition(".")
        if right in ("SH", "SZ", "BJ", "HK", "US"):
            text = f"{right}.{left}"
        elif right in ("O", "N", "OQ", "NQ", "A"):   # 美股交易所后缀
            text = f"US.{left}"
        else:
            text = left
    text = text.replace(".", "")

    # 美股指数
    for key, (secid, _name) in _US_INDEX.items():
        if text in (key, f"US{key}"):
            return SymbolRef(raw=raw, symbol=key, market="us", kind="index",
                             em_secids=[secid] if secid else [],
                             tencent=f"us{key}",
                             sina=f"gb_{key.lower()}")

    # 带前缀
    m = re.fullmatch(r"(SH|SZ|BJ|HK|US)([0-9A-Z]+)", text)
    if m:
        prefix, code = m.group(1), m.group(2)
        if prefix in ("SH", "SZ", "BJ"):
            p = prefix.lower()
            return SymbolRef(raw=raw, symbol=code, market="cn",
                             kind=_guess_cn_kind(code, p),
                             em_secids=[f"{1 if p == 'sh' else 0}.{code}"],
                             tencent=f"{p}{code}", sina=f"{p}{code}")
        if prefix == "HK":
            return SymbolRef(raw=raw, symbol=code.zfill(5), market="hk",
                             kind="stock",
                             em_secids=[f"116.{code.zfill(5)}"],
                             tencent=f"hk{code.zfill(5)}",
                             sina=f"rt_hk{code.zfill(5)}")
        # US：交易所未知 → 三个前缀都试
        return SymbolRef(raw=raw, symbol=code, market="us", kind="stock",
                         em_secids=[f"{ex}.{code}" for ex in _US_EXCHANGES],
                         tencent=f"us{code}", sina=f"gb_{code.lower()}")

    # 裸 6 位数字 = A 股
    if re.fullmatch(r"\d{6}", text):
        if text.startswith(("600", "601", "603", "605", "688", "689", "5")):
            p = "sh"
        elif text.startswith(("920", "43", "83", "87", "4", "8")):
            p = "bj"
        else:
            p = "sz"
        return SymbolRef(raw=raw, symbol=text, market="cn",
                         kind=_guess_cn_kind(text, p),
                         em_secids=[f"{1 if p == 'sh' else 0}.{text}"],
                         tencent=f"{p}{text}", sina=f"{p}{text}")

    # 裸字母 = 美股
    if re.fullmatch(r"[A-Z]{1,6}", text):
        return SymbolRef(raw=raw, symbol=text, market="us", kind="stock",
                         em_secids=[f"{ex}.{text}" for ex in _US_EXCHANGES],
                         tencent=f"us{text}", sina=f"gb_{text.lower()}")

    return None


def market_session(market: str) -> str:
    """粗略判断交易时段（按北京时间，不含节假日日历）。

    只用于给前端标注"现在是不是盘中"，不作为交易依据。
    """
    now = datetime.now()
    if now.weekday() >= 5:
        return "closed"
    t = now.time()
    if market == "cn":
        if dtime(9, 15) <= t <= dtime(9, 25):
            return "auction"
        if dtime(9, 30) <= t <= dtime(11, 30) or dtime(13, 0) <= t <= dtime(15, 0):
            return "open"
        return "closed"
    if market == "us":
        # 美股常规时段 22:30-05:00（冬令时）/ 21:30-04:00（夏令时），粗略取并集
        if t >= dtime(21, 30) or t <= dtime(5, 0):
            return "open"
        return "closed"
    if market == "hk":
        if dtime(9, 30) <= t <= dtime(12, 0) or dtime(13, 0) <= t <= dtime(16, 0):
            return "open"
        return "closed"
    return "unknown"


class RealtimeQuoteAdapter:
    """批量实时快照：东财 → 腾讯 → 新浪，逐级补齐缺失标的。"""

    def __init__(self, timeout: float = 8.0, client_factory=None) -> None:
        self.timeout = timeout
        # 测试注入 httpx.MockTransport 用；生产留空
        self._client_factory = client_factory

    def _client(self) -> httpx.AsyncClient:
        if self._client_factory is not None:
            return self._client_factory()
        return httpx.AsyncClient(timeout=self.timeout, headers=_HEADERS)

    async def get_quotes(
        self, symbols: list[str],
    ) -> dict[str, Any]:
        refs: list[SymbolRef] = []
        invalid: list[str] = []
        seen: set[str] = set()
        for raw in symbols:
            ref = normalize_symbol(raw)
            if ref is None:
                invalid.append(str(raw))
                continue
            key = f"{ref.market}:{ref.symbol}"
            if key in seen:
                continue
            seen.add(key)
            refs.append(ref)

        refs = refs[:MAX_SYMBOLS]
        if not refs:
            return {"quotes": [], "missing": invalid, "source": None,
                    "as_of": _now_str()}

        quotes: dict[str, dict] = {}
        sources: list[str] = []

        async with self._client() as client:
            try:
                got = await self._fetch_eastmoney(client, refs)
                quotes.update(got)
                if got:
                    sources.append("eastmoney")
            except Exception as e:  # noqa: BLE001
                logger.warning("eastmoney realtime failed", error=str(e)[:160])

            missing = [r for r in refs if f"{r.market}:{r.symbol}" not in quotes]
            if missing:
                try:
                    got = await self._fetch_tencent(client, missing)
                    quotes.update(got)
                    if got:
                        sources.append("tencent")
                except Exception as e:  # noqa: BLE001
                    logger.warning("tencent realtime failed", error=str(e)[:160])

            missing = [r for r in refs if f"{r.market}:{r.symbol}" not in quotes]
            if missing:
                try:
                    got = await self._fetch_sina(client, missing)
                    quotes.update(got)
                    if got:
                        sources.append("sina")
                except Exception as e:  # noqa: BLE001
                    logger.warning("sina realtime failed", error=str(e)[:160])

        ordered = [quotes[f"{r.market}:{r.symbol}"] for r in refs
                   if f"{r.market}:{r.symbol}" in quotes]
        missing_raw = invalid + [r.raw for r in refs
                                 if f"{r.market}:{r.symbol}" not in quotes]
        return {
            "quotes": ordered,
            "missing": missing_raw,
            "source": "+".join(sources) or None,
            "as_of": _now_str(),
        }

    # ---- 东财 ----

    async def _fetch_eastmoney(
        self, client: httpx.AsyncClient, refs: list[SymbolRef],
    ) -> dict[str, dict]:
        """按 secid 批量取；美股按 105→106→107 逐轮补齐。"""
        result: dict[str, dict] = {}
        # 非美股一次请求
        cn = [r for r in refs if r.market != "us"]
        if cn:
            secids = [r.em_secids[0] for r in cn]
            rows = await self._em_batch(client, secids)
            for ref in cn:
                row = rows.get(f"{ref.market}:{ref.symbol}")
                if row:
                    result[f"{ref.market}:{ref.symbol}"] = row

        # 美股：按 em_secids 的候选顺序逐轮探测。
        # 不能按交易所前缀重新拼代码 —— 指数是 100.XXX，重拼成 105.XXX 会
        # 命中一只同名的 ETF（如 DJIA → "Global X Dow 30..."），比返空更危险。
        us = [r for r in refs if r.market == "us" and r.em_secids]
        pending = list(us)
        rounds = max((len(r.em_secids) for r in us), default=0)
        for i in range(rounds):
            if not pending:
                break
            secids = [r.em_secids[i] for r in pending if len(r.em_secids) > i]
            if not secids:
                break
            rows = await self._em_batch(client, secids, market="us")
            still: list[SymbolRef] = []
            for ref in pending:
                row = rows.get(f"us:{ref.symbol}")
                if row:
                    result[f"us:{ref.symbol}"] = row
                else:
                    still.append(ref)
            pending = still
        return result

    async def _em_batch(
        self, client: httpx.AsyncClient, secids: list[str],
        market: str = "auto",
    ) -> dict[str, dict]:
        if not secids:
            return {}
        global _em_realtime_host_index
        params = {
            "fltt": "2", "invt": "2",
            "secids": ",".join(secids),
            "fields": ("f2,f3,f4,f5,f6,f8,f9,f12,f13,f14,f15,f16,f17,f18,"
                       "f20,f21,f23"),
        }
        last_exc: Optional[Exception] = None
        payload: dict = {}
        for offset in range(len(_EM_REALTIME_HOSTS)):
            idx = (_em_realtime_host_index + offset) % len(_EM_REALTIME_HOSTS)
            host = _EM_REALTIME_HOSTS[idx]
            try:
                await _throttle()
                resp = await client.get(
                    f"https://{host}/api/qt/ulist.np/get", params=params,
                )
                resp.raise_for_status()
                payload = resp.json() or {}
            except Exception as e:  # noqa: BLE001 - 连接层错误才换镜像
                last_exc = e
                logger.debug("eastmoney realtime host failed",
                             host=host, error=str(e)[:160])
                continue
            # 成功过就置顶，后续请求优先走它；rc=102/data=null 是"代码不匹配"
            # 的正常响应（美股按交易所探测时必然出现），不能当成域名故障。
            _em_realtime_host_index = idx
            break
        else:
            raise last_exc or RuntimeError(
                "no eastmoney realtime host available")

        data = payload.get("data") or {}
        diff = data.get("diff") or []
        if isinstance(diff, dict):  # 兼容老版返回结构
            diff = list(diff.values())

        out: dict[str, dict] = {}
        for item in diff:
            code = str(item.get("f12") or "").strip()
            f13 = item.get("f13")
            if not code:
                continue
            # f13: 0/1=沪深, 100=海外指数, 105/106/107=美股, 116=港股
            mkt = ("us" if f13 in (100, 105, 106, 107)
                   else "hk" if f13 == 116 else "cn")
            if market != "auto" and mkt != market:
                continue
            key = f"{mkt}:{code}"
            out[key] = {
                "symbol": code,
                "market": mkt,
                "name": item.get("f14"),
                "price": _num(item.get("f2")),
                "change_pct": _num(item.get("f3")),
                "change": _num(item.get("f4")),
                "volume": _num(item.get("f5")),
                "amount": _num(item.get("f6")),
                "turnover_pct": _num(item.get("f8")),
                "high": _num(item.get("f15")),
                "low": _num(item.get("f16")),
                "open": _num(item.get("f17")),
                "prev_close": _num(item.get("f18")),
                "total_market_cap": _num(item.get("f20")),
                "float_market_cap": _num(item.get("f21")),
                "pb": _num(item.get("f23")),
                "pe": _num(item.get("f9")),
                "currency": "USD" if mkt == "us" else (
                    "HKD" if mkt == "hk" else "CNY"),
                "ts": _now_str(),
                "source": "eastmoney",
            }
        return out

    # ---- 腾讯 ----

    async def _fetch_tencent(
        self, client: httpx.AsyncClient, refs: list[SymbolRef],
    ) -> dict[str, dict]:
        await _throttle()
        codes = ",".join(r.tencent for r in refs)
        resp = await client.get(
            f"https://qt.gtimg.cn/q={codes}",
            headers={**_HEADERS, "Referer": "https://gu.qq.com/"},
        )
        resp.raise_for_status()
        text = resp.content.decode("gbk", errors="replace")

        by_code = {r.tencent.lower(): r for r in refs}
        out: dict[str, dict] = {}
        for line in text.split(";"):
            line = line.strip()
            if not line.startswith("v_") or "=" not in line:
                continue
            var, _, payload = line.partition("=")
            key_raw = var[2:].lower()
            ref = by_code.get(key_raw)
            if ref is None:
                continue
            parts = payload.strip().strip('"').split("~")
            if len(parts) < 35:
                continue

            def f(idx: int) -> Optional[float]:
                return _num(parts[idx]) if idx < len(parts) else None

            out[f"{ref.market}:{ref.symbol}"] = {
                "symbol": ref.symbol,
                "market": ref.market,
                "name": parts[1] if len(parts) > 1 else None,
                "price": f(3),
                "prev_close": f(4),
                "open": f(5),
                "volume": f(6),
                "change": f(31),
                "change_pct": f(32),
                "high": f(33),
                "low": f(34),
                "amount": f(37),
                "turnover_pct": f(38),
                "pe": f(39),
                "pb": f(46),
                "limit_up": f(47),
                "limit_down": f(48),
                "currency": "USD" if ref.market == "us" else (
                    "HKD" if ref.market == "hk" else "CNY"),
                "ts": _now_str(),
                "source": "tencent",
            }
        return out

    # ---- 新浪 ----

    async def _fetch_sina(
        self, client: httpx.AsyncClient, refs: list[SymbolRef],
    ) -> dict[str, dict]:
        await _throttle()
        codes = ",".join(r.sina for r in refs)
        resp = await client.get(
            f"https://hq.sinajs.cn/list={codes}",
            headers={**_HEADERS, "Referer": "https://finance.sina.com.cn"},
        )
        resp.raise_for_status()
        resp.encoding = "gbk"
        text = resp.text

        out: dict[str, dict] = {}
        for line in text.splitlines():
            line = line.strip()
            if not line.startswith("var hq_str_"):
                continue
            head, _, rest = line.partition("=")
            key_raw = head.replace("var hq_str_", "").strip().lower()
            payload = rest.strip().strip(";").strip('"')
            parts = payload.split(",")
            if len(parts) < 10:
                continue
            ref = next((r for r in refs if r.sina.lower() == key_raw), None)
            if ref is None:
                continue
            if ref.market == "us":
                row = {
                    "name": parts[0],
                    "price": _num(parts[1]),
                    "change_pct": _num(parts[2]),
                    "change": _num(parts[4]),
                    "open": _num(parts[5]),
                    "high": _num(parts[6]),
                    "low": _num(parts[7]),
                    "volume": _num(parts[10]),
                    "prev_close": _num(parts[26]) if len(parts) > 26 else None,
                }
            else:
                row = {
                    "name": parts[0],
                    "open": _num(parts[1]),
                    "prev_close": _num(parts[2]),
                    "price": _num(parts[3]),
                    "high": _num(parts[4]),
                    "low": _num(parts[5]),
                    "volume": _num(parts[8]),
                    "amount": _num(parts[9]),
                }
                prev = row.get("prev_close")
                price = row.get("price")
                if prev and price:
                    row["change"] = round(price - prev, 4)
                    row["change_pct"] = round((price - prev) / prev * 100, 2)
            row.update({
                "symbol": ref.symbol,
                "market": ref.market,
                "currency": "USD" if ref.market == "us" else (
                    "HKD" if ref.market == "hk" else "CNY"),
                "ts": _now_str(),
                "source": "sina",
            })
            out[f"{ref.market}:{ref.symbol}"] = row
        return out
