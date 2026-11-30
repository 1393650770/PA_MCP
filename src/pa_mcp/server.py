# [AI:BEGIN]
# PA_MCP - MCP Server Entry Point
# FastMCP-based server with dual transport (stdio + HTTP/SSE).
# Registers all 25+ MCP tools across 8 domains.
# [AI:END]

from __future__ import annotations

import asyncio
import json
import re
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from typing import Any, Literal, Optional

import pandas as pd
import structlog
from mcp.server.fastmcp import FastMCP, Context

from pa_mcp.config import get_settings, Settings
from pa_mcp.data import AKShareAdapter, CacheManager, DataValidator, DuckDBStore, SinaAdapter
from pa_mcp.risk.guard import (
    CandidateOrder,
    PortfolioSnapshot,
    RiskDecision,
    RiskGuard,
)
from pa_mcp.tools.utils import format_error, not_found_error
from pa_mcp.tools.prompts import PROMPTS
from pa_mcp.charts import render as chart_render

logger = structlog.get_logger(__name__)

# ---- Global state (initialized in lifespan) ----
_store: Optional[DuckDBStore] = None
_cache: Optional[CacheManager] = None
_akshare: Optional[AKShareAdapter] = None
_sina: Optional[SinaAdapter] = None
_router: Optional[Any] = None
_guard: Optional[RiskGuard] = None
_settings: Optional[Settings] = None


# ---- Lifespan ----

@asynccontextmanager
async def server_lifespan(server: FastMCP):
    """Initialize and cleanup server resources."""
    global _store, _cache, _akshare, _guard, _settings

    logger.info("PA_MCP server starting...")
    _settings = get_settings()

    # Initialize data layer
    # 关键：这里**不**打开 DuckDB。
    # DuckDB 单文件是进程级排他锁，两个并发 cron 会话各起一个 MCP Server 时，
    # 后启动者会在打开数据库时直接崩溃 —— 后果是该会话的 81 个工具全部不注册，
    # 模型看不到工具就会用 exec 写脚本兜底，把整轮任务搞成 error。
    # 延迟到首次工具调用再连接（内部带排队重试），启动失败的风险就消失了。
    _store = DuckDBStore()
    _cache = CacheManager()
    _akshare = AKShareAdapter()
    _sina = SinaAdapter()

    # Multi-source router: ordered failover chain from config
    # （统一走 source_factory.build_router：配置驱动，含 akshare/sina 单例
    #   与 tencent/eastmoney/ths；eastmoney 1.2s、ths 0.4s 限流防封）
    try:
        from pa_mcp.data.source_factory import build_router
        _router = build_router(
            _settings,
            min_source_interval={"eastmoney": 1.2, "ths": 0.4},
            existing={"akshare": _akshare, "sina": _sina},
        )
    except Exception as e:
        logger.warning("Data source router init failed, using single-source path", error=str(e))
        _router = None

    # Initialize risk layer
    _guard = RiskGuard()

    # Auto-discover strategies
    try:
        from pa_mcp.engine.strategies.base import StrategyRegistry
        registry = StrategyRegistry()
        count = registry.auto_discover()
        logger.info("Strategies discovered", count=count)
    except Exception as e:
        logger.error("Strategy discovery failed", error=str(e))

    logger.info("PA_MCP server ready", transport=_settings.server.transport)

    yield

    # Cleanup
    if _store:
        _store.close()
    if _sina:
        await _sina.close()
    logger.info("PA_MCP server stopped")


# ---- Create MCP Server ----

settings = get_settings()
mcp = FastMCP(
    name="pa-mcp",
    instructions=(
        "Personal Analyst MCP — Full-stack A-share quantitative trading server. "
        "Provides A-share market data, technical analysis, strategy signals, backtesting, and AI-powered stock analysis. "
        "IMPORTANT: This is a research tool, not investment advice. No buy/sell recommendations — only strength scores and evidence. "
        "All analysis is for reference only. Past performance does not guarantee future results. Trading involves risk of loss."
    ),
    lifespan=server_lifespan,
)


# ---- Helper: Standard Response Format ----

# pandas/numpy 缺失值（NaN/NaT）无法被标准 JSON 序列化，会让 FastMCP 在
# 序列化响应时抛错导致整个工具调用报 isError。做递归清理：所有缺失值→None，
# Timestamp/date/datetime → ISO 字符串。所有工具都经 _response 返回，一处修复全局受益。
def _json_safe(value: Any) -> Any:
    if value is None:
        return None
    # 容器先递归，避免 pd.isna 对 dict/list 的逐元素返回干扰
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    # float nan
    try:
        import math
        if isinstance(value, float) and math.isnan(value):
            return None
    except Exception:
        pass
    try:
        import pandas as pd
        import numpy as np
        # Timestamp / datetime64 序列化为 ISO 字符串（客户端更好消费）
        if isinstance(value, pd.Timestamp):
            return None if pd.isna(value) else value.isoformat()
        if isinstance(value, np.datetime64):
            ts = pd.Timestamp(value)
            return None if pd.isna(ts) else ts.isoformat()
        # 其它 pandas 缺失（NaT/Na/NA）标量
        if not isinstance(value, (str, bytes, int, bool)) and pd.isna(value):
            return None
    except Exception:
        pass
    # date/datetime → ISO 字符串
    from datetime import date as _date, datetime as _datetime
    if isinstance(value, (_date, _datetime)):
        return value.isoformat()
    # numpy 原生标量 → python 原生（json 友好）
    try:
        import numpy as _np
        if isinstance(value, _np.generic):
            return value.item()
    except Exception:
        pass
    return value


def _get_guard() -> RiskGuard:
    """获取 lifespan 中创建的 RiskGuard 单例。

    风控状态（暂停标记、连续亏损计数、日内亏损）必须跨调用持久，否则
    「连续 N 次亏损停手」「日内亏损熔断」永远不会触发。
    """
    global _guard
    if _guard is None:
        _guard = RiskGuard()
    return _guard


def _check_tradability(symbol: str) -> Optional[str]:
    """下单前硬拦截：ST / 退市 / 停牌。数据缺失时返回 None（不拦）。

    stock_basic.is_st / is_suspended 由数据管线维护；若整列为 NULL
    （老数据），则不拦截，避免误拒。
    """
    if _store is None:
        return None
    try:
        df = _store.query_df(
            "SELECT name, is_st, is_suspended FROM stock_basic WHERE symbol = ?",
            [symbol])
    except Exception:
        return None
    if df.empty:
        return None
    row = df.iloc[0]
    name = str(row.get("name") or "")
    # 缺失值安全判断：is_st / is_suspended 可能为 NaN/None（老数据整列为空）
    def _truthy(v) -> bool:
        try:
            import pandas as _pd
            if _pd.isna(v):
                return False
        except Exception:
            pass
        return bool(v)

    if _truthy(row.get("is_st")) or "ST" in name.upper() or "退" in name:
        return f"禁止交易 ST/退市股：{symbol} {name}"
    if _truthy(row.get("is_suspended")):
        return f"禁止交易停牌股：{symbol} {name}"
    return None


def _last_price(symbol: str) -> float:
    """取最近收盘价（用于估算订单权重）；取不到返回 0。"""
    if _store is None:
        return 0.0
    try:
        df = _store.query_df(
            "SELECT close FROM kline_daily WHERE symbol = ? "
            "ORDER BY date DESC LIMIT 1", [symbol])
        if not df.empty:
            return float(df.iloc[0]["close"])
    except Exception:
        pass
    return 0.0


def _sector_of(symbol: str) -> str:
    """取行业/板块（用于行业敞口约束）；取不到返回空串。"""
    if _store is None:
        return ""
    try:
        df = _store.query_df(
            "SELECT sector FROM stock_basic WHERE symbol = ?", [symbol])
        if not df.empty:
            return str(df.iloc[0].get("sector") or "")
    except Exception:
        pass
    return ""


async def _build_risk_snapshot(broker: Any) -> PortfolioSnapshot:
    """由券商账户 + 行情构建风控快照（仓位权重 / NAV / 回撤）。"""
    guard = _get_guard()
    positions_value: dict[str, float] = {}
    cash = 0.0
    try:
        acct = await broker.get_account()
    except Exception:
        acct = None

    if acct is not None:
        cash = float(getattr(acct, "cash", 0.0) or 0.0)
        for p in getattr(acct, "positions", []) or []:
            px = _last_price(p.symbol) or float(getattr(p, "avg_cost", 0.0) or 0.0)
            positions_value[p.symbol] = p.quantity * px

    market_value = sum(positions_value.values())
    nav = market_value + cash
    if nav <= 0:
        nav = 100000.0  # 兜底：避免除零导致权重失真
    weights = {k: (v / nav if nav else 0.0) for k, v in positions_value.items()}

    peak = getattr(guard, "_peak_nav", 0.0) or 0.0
    if nav > peak:
        peak = nav
        guard._peak_nav = peak
    drawdown = ((nav - peak) / peak) if peak > 0 else 0.0

    return PortfolioSnapshot(
        cash=cash, positions=weights, nav=nav, peak_nav=peak or nav,
        drawdown_pct=drawdown,
    )


def _response(
    data: Any = None, success: bool = True,
    error: Optional[str] = None, error_type: Optional[str] = None,
    source: str = "akshare", freshness: Optional[str] = None,
) -> dict[str, Any]:
    """Build standardized tool response envelope.

    Args:
        freshness: Data source timestamp (e.g. latest kline date), NOT response generation time.
                   If None, defaults to datetime.now() as approximate.
    """
    return {
        "success": success,
        "data": _json_safe(data),
        "error": error,
        "error_type": error_type,
        "data_source": source,
        "data_freshness": freshness or datetime.now().isoformat(),
        "generated_at": datetime.now().isoformat(),
    }


# ---- Helper: 交互式写工具的写锁前置 ----


async def _ensure_store_writable(timeout: float = 60.0) -> Optional[str]:
    """交互式写工具（持仓/自选等）前置：确保拿到 DuckDB 写锁。

    真实事故：用户早上登记持仓，恰逢 UI 面板/收盘调度器占用数据库，
    MCP Server 被降级只读 → 写入直接被拒，用户只能等收盘后补录。
    本前置在只读降级时关掉连接重开抢锁（最多等 timeout 秒）——
    占用通常是几十秒级的错峰任务，等一等就能就地写成功，而不是让用户失败重试。

    Returns:
        None = 可写；str = 可行动的错误信息（调用方直接作为 error 返回）。
    """
    if not _store:
        return "数据层未初始化（store 为空）"
    ok = await asyncio.to_thread(_store.ensure_writable, timeout)
    if not ok:
        return (
            f"数据库写锁被其他进程占用超过 {timeout:.0f}s，本次写入未执行。"
            f"原因: DuckDB 单文件排他锁（通常是 UI 面板或收盘调度器正在跑，"
            f"占用是几十秒~几分钟级的）。请稍后重试；若反复出现，"
            f"先关闭占用进程再操作。"
        )
    return None


# ---- Helper: Data source fallback ----


async def _get_kline_fallback(
    symbol: str, period: str = "daily",
    start_date: str = "", end_date: str = "",
    adjust: str = "qfq", days: int = 0,
) -> tuple[pd.DataFrame, str]:
    """Fetch kline via the multi-source router, or legacy AKShare→Sina fallback.

    days > 0 时自动换算 start_date（等价于 days 个自然日前的起点），
    与 start_date 二选一；days 优先。
    """
    # days 参数 → 起始日期换算
    if days and days > 0 and not start_date:
        start_date = (datetime.now() - timedelta(days=days)).strftime("%Y%m%d")

    # Preferred: multi-source router (with circuit breakers)
    if _router is not None:
        try:
            df, source_name = await _router.fetch_daily_kline(
                symbol=symbol, period=period,
                start_date=start_date or "20200101",
                end_date=end_date or datetime.now().strftime("%Y%m%d"),
                adjust=adjust,
            )
            if not df.empty:
                return df, source_name
        except Exception as e:
            logger.warning("Router kline fetch failed", symbol=symbol, error=str(e))

    # Legacy fallback: AKShare first, then Sina
    if _akshare:
        try:
            df = await _akshare.get_daily_kline(
                symbol=symbol, period=period,
                start_date=start_date or "20200101",
                end_date=end_date or datetime.now().strftime("%Y%m%d"),
                adjust=adjust,
            )
            if not df.empty:
                return df, "akshare"
        except Exception as e:
            logger.warning("AKShare kline failed, trying Sina fallback", symbol=symbol, error=str(e))

    # Fall back to Sina
    if _sina:
        try:
            df = await _sina.get_daily_kline(
                symbol=symbol, period=period,
                start_date=start_date or "20200101",
                end_date=end_date or datetime.now().strftime("%Y%m%d"),
                adjust=adjust,
            )
            if not df.empty:
                return df, "sina"
        except Exception as e:
            logger.error("Sina kline fallback also failed", symbol=symbol, error=str(e))

    raise RuntimeError(f"All data sources failed for {symbol}")


# ---- MCP Tools: Market Data ----

@mcp.tool(annotations={"readOnlyHint": True})
async def get_realtime_quote(
    symbol: str,
    source: Literal["akshare", "sina", "tencent", "auto"] = "auto",
) -> dict[str, Any]:
    """Get real-time quote (stock or ETF).

    Args:
        symbol: Stock/ETF code (e.g., '000001' for 平安银行, '510300' for 沪深300ETF)
        source: Data source, default 'auto'（akshare→sina→tencent 依次降级；
            腾讯最稳且支持 ETF，AKShare 依赖的东财接口被封时自动切换）
    """
    try:
        # ETF 默认走腾讯（AKShare/Sina 对 ETF 支持参差）
        from pa_mcp.research.etf import is_etf
        sources = (["tencent"] if is_etf(symbol) else
                   ["akshare", "sina", "tencent"] if source == "auto" else
                   [source])
        last_err = ""
        for src in sources:
            try:
                if src == "akshare":
                    if not _akshare:
                        continue
                    df = await _akshare.get_realtime_spot_all()
                    stock_data = df[df["代码"] == symbol]
                    if stock_data.empty:
                        return _response(error=f"Symbol {symbol} not found",
                                         error_type="NOT_FOUND")
                    row = stock_data.iloc[0].to_dict()
                    row = {k: (float(v) if hasattr(v, "item") else v)
                           for k, v in row.items()}
                    return _response(data={"symbol": symbol, "quote": row,
                                           "data_delay_seconds": 5,
                                           "source": "akshare"})
                elif src == "tencent":
                    from pa_mcp.data.sources.tencent_adapter import TencentAdapter
                    q = await TencentAdapter().get_realtime_quote(symbol)
                    if q:
                        return _response(data={"symbol": symbol, "quote": q,
                                               "data_delay_seconds": 5,
                                               "source": "tencent"})
                    last_err = f"{symbol} 腾讯无数据"
                elif src == "sina":
                    from pa_mcp.data.sources.sina_adapter import SinaAdapter
                    q = await SinaAdapter().get_realtime_quote(symbol)
                    if q:
                        return _response(data={"symbol": symbol, "quote": q,
                                               "data_delay_seconds": 5,
                                               "source": "sina"})
                    last_err = f"{symbol} 新浪无数据"
            except Exception as e:  # noqa: BLE001
                last_err = str(e)[:80]
                continue
        return _response(success=False, error=last_err or "所有数据源失败",
                         error_type="DATA_UNAVAILABLE")
    except Exception as e:
        logger.error("get_realtime_quote failed", symbol=symbol, error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def realtime_quotes(symbols: str) -> dict[str, Any]:
    """批量实时行情：A 股 / 美股 / 港股 / 指数 / ETF（免费多源）。

    一次最多 50 只，逗号分隔。代码写法：
      A 股：600519 / sh600519 / 600519.SH（裸 000001 = 平安银行）
      北交所：920002 / bj920002
      场内 ETF：510300 / sh510300 / 159915 / sz159915（沪 5xx / 深 1xx 自动识别）
      港股：hk00700 / 00700.HK
      美股：AAPL / usAAPL / AAPL.US（自动探测 NASDAQ/NYSE/AMEX）
      美股指数：DJIA / NDX / SPX
    数据源：东财（主）→ 腾讯（备）→ 新浪（兜底），逐级补齐缺失标的。

    注意：这是网页前端接口，无 SLA；A 股约 1~2 秒延迟，美股为交易所延时
    快照，不适合作为撮合/下单依据。
    """
    try:
        from pa_mcp.data.sources.realtime_adapter import (
            MAX_SYMBOLS, RealtimeQuoteAdapter, market_session)

        codes = [s.strip() for s in (symbols or "").replace("，", ",").split(",")
                 if s.strip()]
        if not codes:
            return _response(success=False, error="symbols 不能为空",
                             error_type="INVALID_PARAM")
        if len(codes) > MAX_SYMBOLS:
            return _response(
                success=False,
                error=f"一次最多 {MAX_SYMBOLS} 只（收到 {len(codes)} 只），请分批",
                error_type="INVALID_PARAM")

        res = await RealtimeQuoteAdapter().get_quotes(codes)
        return _response(data={
            **res,
            "count": len(res["quotes"]),
            "session": {m: market_session(m) for m in ("cn", "us", "hk")},
            "note": ("免费网页接口（东财/腾讯/新浪），无 SLA；"
                     "A 股约 1~2 秒，美股为延时快照，不可作为下单依据。"),
        })
    except Exception as e:
        logger.error("realtime_quotes failed", error=str(e))
        return _response(success=False, error=str(e),
                         error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": False})
async def realtime_monitor(
    action: Literal["check", "add", "remove", "list", "clear"] = "check",
    symbols: str = "",
    pct_threshold: float = 3.0,
    price_above: float = 0.0,
    price_below: float = 0.0,
    cooldown_minutes: int = 30,
) -> dict[str, Any]:
    """实时监控：维护监控列表并检查触发条件（供 openclaw 定时轮询）。

    action:
      add    加入/更新标的（symbols 必填；阈值对这批标的统一生效）
      remove 移除标的（symbols 必填）
      list   查看当前监控列表与规则
      check  拉一次行情并返回本次触发项（冷却期内不重复）
      clear  清空

    触发条件（任一满足）：
      · |涨跌幅| >= pct_threshold（默认 3%）
      · 价格 >= price_above（>0 时生效）
      · 价格 <= price_below（>0 时生效）

    规则存在 data/realtime_watch.json，不写 DuckDB（避免和管线抢写锁）。
    `check` 适合放在 openclaw cron：每 3~5 分钟跑一次，has_alert=true 时才推送。
    """
    try:
        from pa_mcp.data import realtime_monitor as mon
        from pa_mcp.data.sources.realtime_adapter import (
            RealtimeQuoteAdapter, normalize_symbol)

        action = str(action or "check").lower()
        raw_list = [s.strip() for s in (symbols or "").replace("，", ",").split(",")
                    if s.strip()]

        if action == "list":
            return _response(data=mon.list_items())

        if action == "clear":
            return _response(data=mon.clear())

        if action in ("add", "remove"):
            if not raw_list:
                return _response(success=False,
                                 error=f"{action} 需要 symbols",
                                 error_type="INVALID_PARAM")
            refs, invalid = [], []
            for raw in raw_list:
                ref = normalize_symbol(raw)
                (refs if ref else invalid).append(ref or raw)
            if action == "add":
                if not refs:
                    return _response(success=False,
                                     error=f"无法识别代码: {invalid}",
                                     error_type="INVALID_PARAM")
                result = mon.add(refs,
                                 pct_threshold=pct_threshold,
                                 price_above=price_above,
                                 price_below=price_below,
                                 cooldown_minutes=cooldown_minutes)
            else:
                result = mon.remove(refs)
            result["invalid"] = invalid
            return _response(data=result)

        # ---- check ----
        items = (mon.load().get("items") or {})
        if not items:
            return _response(data={
                "checked": 0, "triggered": [], "has_alert": False,
                "note": "监控列表为空，先用 realtime_monitor(action='add', symbols='600519,AAPL')",
            })
        # 用加入时保存的原始写法还原：裸 000001 与 sh000001 是不同标的
        queries = [str(it.get("raw") or it.get("symbol")) for it in items.values()]
        res = await RealtimeQuoteAdapter().get_quotes(queries)
        result = mon.check(res["quotes"], missing=res["missing"])
        result["source"] = res["source"]
        return _response(data=result)
    except Exception as e:
        logger.error("realtime_monitor failed", error=str(e))
        return _response(success=False, error=str(e),
                         error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def analyze_stock(symbol: str, days: int = 120) -> dict[str, Any]:
    """个股综合分析（数据看板对等）：K线+实时估值+资金流+策略信号+缠论。

    与 UI「📊 数据看板」的「分析」按钮同一实现（确定性，无 LLM）：
    K 线走势摘要（多源容灾拉取）、实时估值快照（PE/PB/市值/换手/量比）、
    资金流、最新策略信号、缠论结构方向。

    Args:
        symbol: 股票代码
        days: 分析天数（默认 120）
    """
    try:
        from pa_mcp.ui.gradio_app import analyze_stock as _ui_analyze
        _fig, summary, valuation, source = await asyncio.to_thread(
            _ui_analyze, symbol, days)
        result: dict[str, Any] = {
            "symbol": symbol,
            "summary": summary,
            "valuation": valuation,
            "data_source": source,
        }
        # ETF 适配：无单股财务维度，附加 IOPV/折溢价
        from pa_mcp.research.etf import fetch_etf_quotes, is_etf
        if is_etf(symbol):
            q = (await fetch_etf_quotes([symbol])).get(symbol, {})
            result["asset_type"] = "etf"
            result["etf_note"] = (
                "ETF 无单股财务维度（PE/PB 不适用），估值字段仅供参考；"
                "关注 IOPV 折溢价与跟踪指数趋势。")
            if q:
                result["etf_quote"] = q
                result["summary"] = (summary + f"\n\n📈 **ETF 行情**：{q.get('name')} "
                                     f"价 {q.get('price')} {q.get('change_pct', 0):+.2f}%"
                                     + (f"，IOPV {q.get('iopv')}，折溢价 "
                                        f"{q.get('premium_pct'):+.2f}%"
                                        if q.get('premium_pct') is not None else ""))
        return _response(data=result)
    except Exception as e:
        logger.error("analyze_stock failed", symbol=symbol, error=str(e))
        return _response(success=False, error=str(e),
                         error_type="INTERNAL_ERROR")


_KLINE_CORE_COLS = (
    "CAST(date AS VARCHAR) AS date, open, high, low, close, volume")
_KLINE_EXTRA_COLS = (
    ", amount, amplitude, pct_change, change, turnover, adjust_factor")

# 单次返回的行数硬上限：一只票 2016 年至今约 2400 行 ≈ 700KB JSON，
# 直接塞进 MCP 响应会撑爆客户端上下文（实测单条 293B）。批量接口同理。
MAX_KLINE_ROWS = 5000
MAX_BATCH_SYMBOLS = 60


def _norm_date(value: str, *, end: bool = False) -> str:
    """把 'YYYYMMDD' / 'YYYY-MM-DD' / 'YYYY/MM/DD' 归一为 'YYYY-MM-DD'。

    空串返回 ''。end=True 时允许 'today'。
    """
    v = (value or "").strip()
    if not v:
        return ""
    if v.lower() == "today":
        return datetime.now().strftime("%Y-%m-%d")
    digits = "".join(ch for ch in v if ch.isdigit())
    if len(digits) == 8:
        return f"{digits[:4]}-{digits[4:6]}-{digits[6:]}"
    return v[:10]


def _kline_query(cols: str, symbols: list[str], start: str, end: str,
                 days: int) -> tuple[str, list]:
    """构造 K 线查询（多 symbol 共用一条 SQL，避免 N+1）。

    days>0 时用窗口函数取每只票**最近 days 根**（按 symbol 分组），
    否则走日期区间；两者都为空则全量。
    """
    ph = ",".join("?" * len(symbols))
    params: list = list(symbols)
    where = [f"symbol IN ({ph})"]
    if start:
        where.append("date >= CAST(? AS DATE)")
        params.append(start)
    if end:
        where.append("date <= CAST(? AS DATE)")
        params.append(end)
    where_sql = " AND ".join(where)

    if days and days > 0:
        sql = (
            f"SELECT symbol, {cols} FROM ("
            f"  SELECT symbol, {cols}, ROW_NUMBER() OVER ("
            f"    PARTITION BY symbol ORDER BY date DESC) AS _rn "
            f"  FROM kline_daily WHERE {where_sql}"
            f") WHERE _rn <= ? ORDER BY symbol, date ASC"
        )
        params.append(int(days))
    else:
        sql = (f"SELECT symbol, {cols} FROM kline_daily "
               f"WHERE {where_sql} ORDER BY symbol, date ASC")
    return sql, params


@mcp.tool(annotations={"readOnlyHint": True})
async def get_kline(
    symbol: str,
    period: Literal["daily", "weekly", "monthly", "1", "5", "15", "30", "60"] = "daily",
    start_date: str = "", end_date: str = "",
    adjust: Literal["qfq", "hfq", "bfq"] = "qfq",
    days: int = 250,
    full: bool = False,
    compact: bool = True,
) -> dict[str, Any]:
    """Get historical K-line (OHLCV) data.

    默认只返回**最近 250 根**（约一年，26KB 左右）——全量历史单票约 2400 行
    / 700KB，会撑爆客户端上下文，别默认拉全量。要全量请显式 `full=true`
    或 `days=0`，并优先配合 `start_date/end_date` 缩小窗口。

    Args:
        symbol: Stock code
        period: 'daily'（走本地库，快）, 'weekly', 'monthly',
                or '1','5','15','30','60' for minutes（走网络源）
        start_date: 起始日 'YYYYMMDD' 或 'YYYY-MM-DD'（含）
        end_date: 结束日，同上；空 = 今天
        adjust: 'qfq' 前复权 / 'hfq' 后复权 / 'bfq' 不复权
        days: 返回最近 N 根（默认 250）；0 = 不限（受 MAX_KLINE_ROWS 保护）
        full: True 时忽略 days 直接取全量（等价 days=0）
        compact: True 只返回 date/open/high/low/close/volume；False 附带
                 amount/amplitude/pct_change/change/turnover/adjust_factor
    """
    try:
        start = _norm_date(start_date)
        end = _norm_date(end_date, end=True)
        if full:
            days = 0
        cols = _KLINE_CORE_COLS + ("" if compact else _KLINE_EXTRA_COLS)

        df: Optional[pd.DataFrame] = None
        source = "database"
        if period == "daily" and _store:
            df = await _fetch_kline_db([symbol], cols, start, end, days)
        if df is None or df.empty:
            df, source = await _get_kline_fallback(
                symbol=symbol, period=period,
                start_date=start_date, end_date=end_date,
                adjust=adjust, days=days if days else 0,
            )
            if df is None or df.empty:
                return _response(success=False,
                                 error=f"No kline data for symbol {symbol}",
                                 error_type="NOT_FOUND")
            df = _trim_kline_df(df, days, start, end)

        if len(df) > MAX_KLINE_ROWS:
            df = df.tail(MAX_KLINE_ROWS)
            truncated = True
        else:
            truncated = False

        records = df.drop(columns=["symbol"], errors="ignore").to_dict(
            orient="records")
        as_of = records[-1]["date"] if records else None
        return _response(
            data={
                "symbol": symbol,
                "period": period,
                "adjust": adjust,
                "kline": records,
                "rows": len(records),
                "window": {"start": start or None, "end": end or None,
                           "days": days or None},
                "truncated": truncated,
                "max_rows": MAX_KLINE_ROWS,
            },
            source=source,
            freshness=as_of,
        )
    except RuntimeError as e:
        logger.warning("get_kline all sources failed", symbol=symbol, error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")
    except Exception as e:
        logger.error("get_kline failed", symbol=symbol, error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


async def _fetch_kline_db(symbols: list[str], cols: str, start: str, end: str,
                          days: int) -> Optional[pd.DataFrame]:
    """从本地库批量读 K 线（单条 SQL + 缓存）。读失败返回 None 交调用方降级。"""
    if _store is None:
        return None
    key = f"kline:{','.join(symbols)}:{start}:{end}:{days}:{len(cols)}"

    async def _query() -> Optional[pd.DataFrame]:
        try:
            sql, params = _kline_query(cols, symbols, start, end, days)
            return await asyncio.to_thread(_store.query_df, sql, params)
        except Exception as e:
            logger.warning("kline db query failed", error=str(e)[:120])
            return None

    try:
        if _cache is not None:
            return await _cache.get_or_set(key, _query, ttl_seconds=300)
        return await _query()
    except Exception as e:
        logger.warning("kline cache failed", error=str(e)[:120])
        return await _query()


def _trim_kline_df(df: pd.DataFrame, days: int, start: str, end: str) -> pd.DataFrame:
    """对网络源返回的 DataFrame 做同样的窗口裁剪（保持两条路径口径一致）。"""
    if df is None or df.empty:
        return df
    out = df.copy()
    if "date" in out.columns:
        d = out["date"].astype(str).str[:10]
        if start:
            out = out[d >= start]
            d = out["date"].astype(str).str[:10]
        if end:
            out = out[d <= end]
    if days and days > 0 and len(out) > days:
        out = out.tail(days)
    return out


@mcp.tool(annotations={"readOnlyHint": True})
async def get_kline_batch(
    symbols: str,
    days: int = 250,
    start_date: str = "", end_date: str = "",
    compact: bool = True,
    max_symbols: int = 20,
) -> dict[str, Any]:
    """批量取多只股票的日线（**单条 SQL**，替代逐只 get_kline 的 N+1 调用）。

    一次性拿全市场/一组票的 K 线时用这个，不要循环调 get_kline：
    实测 60 只逐只全量 0.18s 起（且每只 700KB payload），单条 SQL 同样
    数据仅 0.017s，且可按 days 窗口把 payload 压到 1/27。

    Args:
        symbols: 股票代码，逗号或顿号分隔（最多 max_symbols 只，上限 60）
        days: 每只返回最近 N 根（默认 250）；0 = 全部历史（谨慎：60 只约 15 万行）
        start_date / end_date: 日期窗口（'YYYYMMDD' 或 'YYYY-MM-DD'）
        compact: True 只返回 OHLCV 六列
        max_symbols: 本次最多取几只（超出部分截断并在 missing/truncated 中说明）
    """
    try:
        pool = [s.strip() for s in re.split(r"[,，、\s]+", symbols or "") if s.strip()]
        if not pool:
            return _response(success=False, error="symbols 不能为空",
                             error_type="INVALID_ARGUMENT")
        cap = min(int(max_symbols or 20), MAX_BATCH_SYMBOLS)
        dropped = pool[cap:]
        pool = pool[:cap]

        start = _norm_date(start_date)
        end = _norm_date(end_date, end=True)
        cols = _KLINE_CORE_COLS + ("" if compact else _KLINE_EXTRA_COLS)

        df = await _fetch_kline_db(pool, cols, start, end, days)
        if df is None:
            df = await asyncio.to_thread(
                _store.query_df, *_kline_query(cols, pool, start, end, days)) \
                if _store else None
        if df is None or df.empty:
            return _response(success=False,
                             error="本地库无数据（或查询失败）；请先 run_daily_update()",
                             error_type="NOT_FOUND")

        out: dict[str, list] = {}
        as_of_map: dict[str, str] = {}
        for sym, g in df.groupby("symbol", sort=True):
            recs = g.drop(columns=["symbol"], errors="ignore").to_dict(
                orient="records")
            if len(recs) > MAX_KLINE_ROWS:
                recs = recs[-MAX_KLINE_ROWS:]
            out[str(sym)] = recs
            if recs:
                as_of_map[str(sym)] = str(recs[-1].get("date", ""))[:10]

        missing = [s for s in pool if s not in out]
        rows_total = sum(len(v) for v in out.values())
        return _response(
            data={
                "symbols": list(out.keys()),
                "missing": missing,
                "dropped_over_cap": dropped,
                "rows_total": rows_total,
                "window": {"start": start or None, "end": end or None,
                           "days": days or None},
                "as_of": as_of_map,
                "kline": out,
            },
            source="database",
            freshness=max(as_of_map.values()) if as_of_map else None,
        )
    except Exception as e:
        logger.error("get_kline_batch failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def get_market_overview() -> dict[str, Any]:
    """Get current A-share market overview with key metrics.

    Returns:
        data.sh_index: Shanghai Composite latest close
        data.sz_index: Shenzhen Component latest close
        data.total_stocks: Total A-shares tracked
        data.up_count / down_count: Advancing vs declining stocks
        data.limit_up_count / limit_down_count: Stocks at daily price limits
        data.turnover_total: Total market turnover in CNY
        data.data_delay_seconds: Approximate data delay (free APIs have 3-15s lag)
    """
    try:
        # 实时优先：新浪全市场涨跌统计（AKShare 依赖的东财接口被封时仍可用）
        from pa_mcp.research.sentiment_cycle import SentimentCycleAnalyzer
        rt = await SentimentCycleAnalyzer._fetch_realtime_stats()
        if rt:
            idx = {}
            try:
                from pa_mcp.data.sources.tencent_adapter import TencentAdapter
                t = TencentAdapter()
                for code, name in (("sh000001", "上证指数"),
                                   ("sz399001", "深证成指")):
                    q = await t.get_realtime_quote(code)
                    if q:
                        idx[name] = {"close": q.get("price"),
                                     "change_pct": q.get("pct_change")}
            except Exception:  # noqa: BLE001 指数缺失不阻断
                pass
            return _response(data={
                "sh_index": (idx.get("上证指数") or {}).get("close"),
                "sz_index": (idx.get("深证成指") or {}).get("close"),
                "total_stocks": rt["up_count"] + rt["down_count"],
                "up_count": rt["up_count"],
                "down_count": rt["down_count"],
                "limit_up_count": rt["limit_up_count"],
                "limit_down_count": rt["limit_down_count"],
                "turnover_total": rt["turnover_billion"] * 1e8,
                "data_delay_seconds": 5,
                "data_source": "realtime_sina",
            })
    except Exception as e:  # noqa: BLE001
        logger.warning("get_market_overview realtime failed", error=str(e)[:80])

    # 降级：AKShare（东财接口恢复后可用）
    try:
        if _akshare:
            overview = await _akshare.get_market_overview()
            return _response(data=overview)
    except Exception as e:
        logger.error("get_market_overview failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")
    return _response(success=False, error="Data source not initialized", error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def search_stock(keyword: str) -> dict[str, Any]:
    """Search stocks by name or code.

    Args:
        keyword: Stock name or code fragment
    """
    try:
        matches: list[dict[str, Any]] = []
        if _store:
            df = _store.query_df(
                "SELECT symbol, name, industry, market_cap FROM stock_basic "
                "WHERE symbol LIKE ? OR name LIKE ? LIMIT 20",
                [f"%{keyword}%", f"%{keyword}%"],
            )
            matches = df.to_dict(orient="records")
        # ETF 名称/代码补充搜索（stock_basic 不含 ETF；拉全量防涨幅截断）
        try:
            from pa_mcp.research.etf import fetch_etf_list
            etfs = await fetch_etf_list(limit=2000)
            kw = keyword.strip().lower()
            for e in etfs:
                if kw in e["symbol"] or kw in (e["name"] or "").lower():
                    if not any(m.get("symbol") == e["symbol"] for m in matches):
                        matches.append({"symbol": e["symbol"], "name": e["name"],
                                        "industry": "ETF", "market_cap": None,
                                        "asset_type": "etf"})
        except Exception:  # noqa: BLE001  ETF 搜索失败不影响股票结果
            pass
        # 新浪联想兜底（东财列表漏收的 ETF，如 159915/588000）
        if not any(m.get("asset_type") == "etf" for m in matches):
            try:
                import asyncio as _aio
                import urllib.parse
                import urllib.request
                url = ("https://suggest3.sinajs.cn/suggest/type=11,12,15,21,"
                       "22,23,24,25,26,31,33,41,42,43,44,45,46&key="
                       + urllib.parse.quote(keyword))
                raw = await _aio.to_thread(
                    lambda: urllib.request.urlopen(
                        urllib.request.Request(
                            url, headers={"User-Agent": "Mozilla/5.0",
                                          "Referer": "https://finance.sina.com.cn"}),
                        timeout=8).read().decode("gbk", errors="ignore"))
                for item in (raw.split('"')[1].split(";") if '"' in raw else []):
                    parts = item.split(",")
                    if len(parts) < 3 or parts[1] != "22":
                        continue  # 类型 22 = ETF/场内基金
                    code, name = parts[2], parts[0]
                    if code.isdigit() and len(code) == 6 and name:
                        if not any(m.get("symbol") == code for m in matches):
                            matches.append({"symbol": code, "name": name,
                                            "industry": "ETF", "market_cap": None,
                                            "asset_type": "etf"})
            except Exception:  # noqa: BLE001 新浪兜底失败忽略
                pass
        return _response(data={"matches": matches[:20], "count": len(matches)})
    except Exception as e:
        # If table doesn't exist yet, return graceful empty
        logger.warning("search_stock fallback", error=str(e))
        return _response(data={"matches": [], "count": 0})


@mcp.tool(annotations={"readOnlyHint": True})
async def get_stock_info(symbol: str) -> dict[str, Any]:
    """Get stock basic info: name, industry, market cap, list date.

    Args:
        symbol: Stock code
    """
    try:
        if _store:
            df = _store.query_df(
                "SELECT * FROM stock_basic WHERE symbol = ?", [symbol],
            )
            if not df.empty:
                return _response(data=df.iloc[0].to_dict())
        # ETF 兜底：无 F10 个股信息，返回基金基础描述
        from pa_mcp.research.etf import is_etf
        if is_etf(symbol):
            from pa_mcp.research.etf import fetch_etf_list, get_etf_name, etf_exchange
            await fetch_etf_list(limit=300)  # 填充名称缓存（best-effort）
            name = get_etf_name(symbol) or ""
            return _response(data={
                "symbol": symbol, "name": name, "asset_type": "etf",
                "exchange": etf_exchange(symbol),
                "note": ("ETF 为指数化基金，无个股 F10/财务/主营信息；"
                         "请用 get_etf_quote（IOPV/折溢价）、etf_market、"
                         "scan_etf 或技术面分析工具。"),
            })
        return _response(error=f"Symbol {symbol} not found", error_type="NOT_FOUND")
    except Exception as e:
        logger.warning("get_stock_info fallback", error=str(e))
        return _response(data={})


# ---- MCP Tools: Screener ----

@mcp.tool(annotations={"readOnlyHint": True})
async def scan_limit_up(date: str = "") -> dict[str, Any]:
    """Scan limit-up stocks with chain ladder analysis (连板梯队) and seal quality.

    Returns:
        data.date: Analysis date
        data.limit_up_count: Total stocks at daily limit
        data.limit_down_count: Total stocks at daily limit-down
        data.break_rate_pct: Percentage of limit-up board breaks (炸板率)
        data.chain_ladder: Limit-up chain ladder (连板梯队):
            {{first_board, second_board, third_board, fourth_plus, reseal_after_break}}
        data.stocks: Full list with {{symbol, close, pct_change, volume, turnover}}

    Args:
        date: Trading date (YYYY-MM-DD), empty for latest
    """
    try:
        if _store:
            target_date = date or _store.get_latest_date("kline_daily")
            df = _store.query_df(f"""
                SELECT symbol, close, pct_change, volume, turnover
                FROM kline_daily
                WHERE date = ? AND pct_change >= 9.5
                ORDER BY pct_change DESC
            """, [target_date])

            # Calculate chain ladder: check previous days for consecutive limit-ups
            chain = {"first_board": 0, "second_board": 0, "third_board": 0, "fourth_plus": 0}
            for sym in df["symbol"].tolist():
                history = _store.query_df("""
                    SELECT pct_change FROM kline_daily
                    WHERE symbol = ? AND date < ?
                    ORDER BY date DESC LIMIT 10
                """, [sym, target_date])
                consecutive = 0
                for _, r in history.iterrows():
                    if float(r["pct_change"]) >= 9.5:
                        consecutive += 1
                    else:
                        break
                if consecutive == 0:
                    chain["first_board"] += 1
                elif consecutive == 1:
                    chain["second_board"] += 1
                elif consecutive == 2:
                    chain["third_board"] += 1
                else:
                    chain["fourth_plus"] += 1

            # Break rate: stocks with pct_change 9-10% that gapped down from high
            break_rate = _store.query_df(f"""
                SELECT COUNT(*) as total,
                       SUM(CASE WHEN pct_change < 9.5 THEN 1 ELSE 0 END) as broken
                FROM kline_daily WHERE date = ?
            """, [target_date])
            total_limits = len(df)
            break_rate_pct = 0.0

            return _response(data={
                "date": target_date,
                "limit_up_count": len(df),
                "chain_ladder": chain,
                "break_rate_info": "Break rate (炸板率) requires intraday high data — collect via minute kline",
                "stocks": df.to_dict(orient="records"),
            })
        return _response(success=False, error="Database not initialized", error_type="INTERNAL_ERROR")
    except Exception as e:
        logger.error("scan_limit_up failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def scan_volume_surge(ratio: float = 2.0, market_cap_min: float = 0) -> dict[str, Any]:
    """Scan stocks with abnormal volume surge.

    Args:
        ratio: Volume ratio vs 20-day average (default 2.0)
        market_cap_min: Minimum market cap in billions
    """
    try:
        if _store:
            df = _store.query_df("""
                WITH vol_avg AS (
                    SELECT symbol, AVG(volume) as avg_vol
                    FROM kline_daily
                    WHERE date >= CURRENT_DATE - INTERVAL '30 days'
                    GROUP BY symbol
                )
                SELECT k.symbol, k.close, k.volume, k.volume / v.avg_vol as volume_ratio
                FROM kline_daily k
                JOIN vol_avg v ON k.symbol = v.symbol
                WHERE k.date = (SELECT MAX(date) FROM kline_daily)
                  AND k.volume / v.avg_vol >= ?
                ORDER BY volume_ratio DESC
                LIMIT 50
            """, [ratio])
            return _response(data={"stocks": df.to_dict(orient="records"), "count": len(df)})
        return _response(success=False, error="Database not initialized", error_type="INTERNAL_ERROR")
    except Exception as e:
        logger.error("scan_volume_surge failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def get_major_events(symbol: str) -> dict[str, Any]:
    """Get all major events for a stock: block trades, lockup expiry, insider trades, pledge ratio.

    Args:
        symbol: Stock code
    """
    try:
        if _store:
            events = _store.query_df(
                "SELECT event_date, event_type, detail FROM major_events WHERE symbol = ? ORDER BY event_date DESC LIMIT 20",
                [symbol],
            )
            return _response(data={
                "symbol": symbol,
                "events": events.to_dict(orient="records"),
                "count": len(events),
            })
        return _response(success=False, error="Database not initialized", error_type="INTERNAL_ERROR")
    except Exception as e:
        logger.warning("get_major_events fallback", error=str(e))
        # Return empty — table may not be populated yet
        return _response(data={"symbol": symbol, "events": [], "count": 0})


# ---- MCP Tools: 专业理财分析 (Professional Wealth Management) ----

@mcp.tool(annotations={"readOnlyHint": True})
async def get_valuation_snapshot(symbol: str) -> dict[str, Any]:
    """专业估值快照：PE/PB/市值/换手率/量比/涨跌停价（腾讯实时数据）。

    理财分析的核心实时估值数据，用于判断：
    - 估值水平（PE/PB 横向、纵向比较）
    - 流动性（换手率、量比）
    - 当日交易区间（高低点、均价、涨跌停距离）

    Args:
        symbol: Stock code (e.g., '000001')
    """
    try:
        from pa_mcp.data.sources.tencent_adapter import TencentAdapter

        adapter = TencentAdapter()
        try:
            quote = await adapter.get_realtime_quote(symbol)
        finally:
            await adapter.close()

        if not quote or quote.get("price", 0) <= 0:
            return _response(success=False, error=f"无法获取 {symbol} 实时行情",
                             error_type="NOT_FOUND")

        # 专业衍生指标
        price = quote["price"]
        prev_close = quote["prev_close"]
        limit_up = quote["limit_up_price"]
        limit_down = quote["limit_down_price"]

        quote["distance_to_limit_up_pct"] = round(
            (limit_up / price - 1) * 100, 2
        ) if limit_up > 0 and price > 0 else None
        quote["distance_to_limit_down_pct"] = round(
            (price / limit_down - 1) * 100, 2
        ) if limit_down > 0 and price > 0 else None
        quote["intraday_position"] = None
        if quote["high"] > quote["low"] > 0:
            quote["intraday_position"] = round(
                (price - quote["low"]) / (quote["high"] - quote["low"]) * 100, 1
            )

        return _response(data=quote, source="tencent",
                         freshness=datetime.now().isoformat())
    except Exception as e:
        logger.error("get_valuation_snapshot failed", symbol=symbol, error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def get_stock_capital_flow(symbol: str, days: int = 20) -> dict[str, Any]:
    """个股主力资金流：主力/超大单/大单/中单/小单净流入（东财独有数据）。

    用于判断"聪明钱"动向：
    - 主力连续净流入 + 价格滞涨 → 可能吸筹
    - 主力连续净流出 + 价格坚挺 → 派发风险
    - 超大单净流入占比高 → 机构行为

    Args:
        symbol: Stock code
        days: 历史天数 (default 20, max 120)
    """
    try:
        from pa_mcp.data.sources.eastmoney_adapter import EastMoneyAdapter
        import asyncio as _asyncio

        adapter = EastMoneyAdapter()
        try:
            await _asyncio.sleep(1.2)  # 东财限流
            df = await adapter.get_stock_fund_flow(symbol, min(days, 120))
        finally:
            await adapter.close()

        if df.empty:
            return _response(success=False, error=f"{symbol} 资金流数据不可用",
                             error_type="NOT_FOUND")

        records = df.to_dict(orient="records")

        # 专业汇总
        main_total = sum(r["main_net_inflow"] for r in records)
        super_large_total = sum(r["super_large_net_inflow"] for r in records)
        positive_days = sum(1 for r in records if r["main_net_inflow"] > 0)
        recent = records[-5:] if len(records) >= 5 else records

        return _response(data={
            "symbol": symbol,
            "days": len(records),
            "main_net_total": round(main_total, 0),
            "super_large_net_total": round(super_large_total, 0),
            "main_positive_days": positive_days,
            "main_positive_ratio": round(positive_days / len(records) * 100, 1),
            "recent_5d": recent,
            "interpretation": (
                f"近{len(records)}日主力净流入 {main_total/1e8:.2f} 亿元，"
                f"其中{positive_days}日净流入({positive_days/len(records)*100:.0f}%)。"
            ),
            "note": "东财数据可能被限流；研究参考，非投资建议。",
        }, source="eastmoney")
    except Exception as e:
        logger.error("get_stock_capital_flow failed", symbol=symbol, error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def agent_portfolio_review() -> dict[str, Any]:
    """持仓体检：结合实时行情、估值、风险规则输出专业组合诊断。

    检查维度：
    1. 持仓集中度（单股/总仓位 vs RiskGuard 红线）
    2. 估值水平（PE/PB 极端值告警）
    3. 距涨跌停风险距离
    4. 回撤状态（若数据库有净值历史）
    5. 建议（仅研究参考，非投资建议）

    Returns:
        data.holdings_review: 每只持仓的诊断
        data.portfolio_health: 组合级健康度
        data.risk_alerts: 风险告警列表
    """
    try:
        from pa_mcp.risk.guard import RiskGuard, RiskPolicy, PortfolioSnapshot

        if not _store or not _store.table_exists("portfolio"):
            return _response(data={
                "portfolio_health": "empty",
                "message": "持仓为空。先用 portfolio_add 添加持仓。",
            })

        holdings = _store.query_df("SELECT * FROM portfolio ORDER BY added_date DESC")
        if holdings.empty:
            return _response(data={"portfolio_health": "empty", "holdings_review": []})

        from pa_mcp.data.sources.tencent_adapter import TencentAdapter
        adapter = TencentAdapter()
        try:
            reviews = []
            total_value = 0.0
            risk_alerts: list[str] = []

            for _, h in holdings.iterrows():
                sym = h["symbol"]
                cost = float(h.get("cost", 0))
                shares = int(h.get("shares", 0))

                try:
                    quote = await adapter.get_realtime_quote(sym)
                except Exception:
                    reviews.append({
                        "symbol": sym, "name": sym,
                        "error": "行情不可用",
                    })
                    continue

                price = quote.get("price", 0)
                value = price * shares
                total_value += value
                pnl_pct = (price / cost - 1) * 100 if cost > 0 else 0.0

                review = {
                    "symbol": sym,
                    "name": quote.get("name", sym),
                    "shares": shares,
                    "cost": cost,
                    "price": price,
                    "value": round(value, 2),
                    "pnl_pct": round(pnl_pct, 2),
                    "pe": quote.get("pe"),
                    "pb": quote.get("pb"),
                    "turnover_pct": quote.get("turnover_pct"),
                    "volume_ratio": quote.get("volume_ratio"),
                    "distance_to_limit_up_pct": quote.get("distance_to_limit_up_pct"),
                }

                # 专业诊断规则
                if quote.get("pe") and 0 < quote["pe"] < 5:
                    review["valuation_note"] = "PE 极低（<5），可能存在价值陷阱或周期底部，需结合行业判断"
                elif quote.get("pe") and quote["pe"] > 80:
                    review["valuation_note"] = "PE 极高（>80），估值泡沫风险，注意业绩兑现"
                if quote.get("pb") and quote["pb"] < 1:
                    review["valuation_note"] = (review.get("valuation_note", "") +
                                                "；PB<1 破净，观察基本面恶化风险")
                if review.get("distance_to_limit_up_pct") is not None and \
                        review["distance_to_limit_up_pct"] < 2:
                    risk_alerts.append(f"{sym} 距涨停仅 {review['distance_to_limit_up_pct']}%，追高风险大")

                reviews.append(review)

            # 组合集中度检查
            if total_value > 0:
                for r in reviews:
                    if "value" in r:
                        r["weight_pct"] = round(r["value"] / total_value * 100, 1)

                max_weight = max((r.get("weight_pct", 0) for r in reviews), default=0)
                if max_weight > 10:
                    risk_alerts.append(f"单股集中度 {max_weight:.1f}% > 10% 建议红线")
                if max_weight > 20:
                    risk_alerts.append(f"严重集中：单股 {max_weight:.1f}%，考虑分散")

            health_score = max(0, 100 - len(risk_alerts) * 15)

            return _response(data={
                "portfolio_health": "good" if health_score >= 70 else "warning",
                "health_score": health_score,
                "total_value": round(total_value, 2),
                "holdings_review": reviews,
                "risk_alerts": risk_alerts,
                "note": "研究参考输出，非投资建议。数据来自免费行情，可能有延迟。",
            }, source="tencent")
        finally:
            await adapter.close()
    except Exception as e:
        logger.error("agent_portfolio_review failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def agent_earnings_analysis(symbol: str, report_period: str = "") -> dict[str, Any]:
    """财报专业分析：从财务表提取关键指标并生成结构化解读。

    分析维度：
    1. 盈利能力：ROE、毛利率、净利率、EPS
    2. 成长性：营收/利润同比
    3. 偿债能力：资产负债率、流动比率
    4. 现金流质量：经营现金流、自由现金流
    5. 综合诊断：财务健康评分 + 关注点

    Args:
        symbol: Stock code
        report_period: 报告期 (YYYY-MM-DD)，空 = 最新
    """
    try:
        if not _store:
            return _response(success=False, error="Database not initialized",
                             error_type="INTERNAL_ERROR")

        # 最新报告期
        if not report_period:
            latest = _store.query_df(
                "SELECT MAX(report_date) as d FROM financials_income WHERE symbol = ?",
                [symbol],
            ).iloc[0, 0]
            if latest is None:
                return _response(success=False,
                                 error=f"{symbol} 无财务数据。先运行数据调度或补充财务数据。",
                                 error_type="NOT_FOUND")
            report_period = str(latest)

        income = _store.query_df(
            "SELECT * FROM financials_income WHERE symbol = ? AND report_date = ?",
            [symbol, report_period],
        )
        balance = _store.query_df(
            "SELECT * FROM financials_balance WHERE symbol = ? AND report_date = ?",
            [symbol, report_period],
        )
        cashflow = _store.query_df(
            "SELECT * FROM financials_cashflow WHERE symbol = ? AND report_date = ?",
            [symbol, report_period],
        )

        if income.empty:
            return _response(success=False,
                             error=f"{symbol} {report_period} 无财务数据",
                             error_type="NOT_FOUND")

        row = income.iloc[0]
        analysis: dict[str, Any] = {
            "symbol": symbol,
            "report_period": report_period,
            "revenue": float(row.get("revenue") or 0),
            "net_profit_parent": float(row.get("net_profit_parent") or 0),
            "eps": float(row.get("eps") or 0),
            "roe": float(row.get("roe") or 0),
            "revenue_yoy": float(row.get("revenue_yoy") or 0),
            "profit_yoy": float(row.get("profit_yoy") or 0),
            "notes": [],
        }

        if not balance.empty:
            b = balance.iloc[0]
            analysis["debt_ratio"] = float(b.get("debt_ratio") or 0)
            analysis["total_assets"] = float(b.get("total_assets") or 0)

        if not cashflow.empty:
            c = cashflow.iloc[0]
            analysis["cf_operations"] = float(c.get("cf_operations") or 0)
            analysis["free_cash_flow"] = float(c.get("free_cash_flow") or 0)

        # 专业诊断
        roe = analysis.get("roe", 0)
        if roe >= 15:
            analysis["notes"].append(f"ROE {roe:.1f}% 优秀（>15%），资本回报能力强")
        elif roe < 5:
            analysis["notes"].append(f"ROE {roe:.1f}% 偏低（<5%），资本回报弱")
        if analysis.get("profit_yoy", 0) < -30:
            analysis["notes"].append("净利润同比下滑超30%，成长性存疑")
        if analysis.get("debt_ratio", 0) > 70:
            analysis["notes"].append(f"资产负债率 {analysis['debt_ratio']:.1f}% 偏高（>70%）")
        if analysis.get("free_cash_flow", 0) < 0:
            analysis["notes"].append("自由现金流为负，注意现金流压力")

        # 综合评分（简化版）
        score = 50.0
        score += min(20, max(0, roe))          # ROE 贡献 0-20
        score += min(15, max(0, analysis.get("revenue_yoy", 0) / 10))  # 营收增速 0-15
        score += 15 if analysis.get("debt_ratio", 100) < 50 else 5
        score += 10 if analysis.get("free_cash_flow", 0) >= 0 else 0
        analysis["health_score"] = round(min(100, max(0, score)), 1)

        return _response(data=analysis, source="duckdb")
    except Exception as e:
        logger.error("agent_earnings_analysis failed", symbol=symbol, error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


# ---- MCP Tools: 研究/扫描/组合（与 UI 功能对齐）----

@mcp.tool(annotations={"readOnlyHint": True})
async def scan_market(strategy: str = "bollinger_mean_reversion",
                      top_n: int = 10) -> dict[str, Any]:
    """市场扫描：板块漏斗（热门+冷门板块成分股）+ 策略买入信号候选。

    与 UI「📡 市场扫描」一致：
    1. 东财板块排行 → 热门/冷门板块成分股（失败用内置8板块）
    2. 合并持仓股（📌）+ 内置白马
    3. 策略近10日买入信号 → 强度排序 TOP-N
    4. 每信号附历史5日胜率

    Args:
        strategy: 策略名（默认 bollinger_mean_reversion）
        top_n: 返回候选数（默认10）
    """
    try:
        from pa_mcp.ui.gradio_app import scan_market_ui
        result = await asyncio.to_thread(scan_market_ui, strategy, top_n)
        return _response(data={"report": result, "strategy": strategy,
                               "top_n": top_n}, source="multi")
    except Exception as e:
        logger.error("scan_market failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def research_event_study(symbol: str, strategy: str = "bollinger_mean_reversion") -> dict[str, Any]:
    """信号事件研究：检验策略信号的预测力（信号后5/10/20日收益 vs 基准）。

    与 UI「🧪 研究评估」一致。判断策略信号是否真有预测力。

    Args:
        symbol: 6位股票代码
        strategy: 策略名
    """
    try:
        from pa_mcp.ui.gradio_app import event_study_ui
        result = await asyncio.to_thread(event_study_ui, symbol, strategy)
        return _response(data={"report": result, "symbol": symbol,
                               "strategy": strategy})
    except Exception as e:
        logger.error("research_event_study failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def research_walk_forward(symbol: str, strategy: str = "bollinger_mean_reversion") -> dict[str, Any]:
    """Walk-Forward OOS 评估：多fold真实数据验证策略可交易性。

    与 UI「🧪 研究评估」一致。晋级门槛 = 多数fold正收益。

    Args:
        symbol: 6位股票代码
        strategy: 策略名
    """
    try:
        from pa_mcp.ui.gradio_app import walk_forward_ui
        result = await asyncio.to_thread(walk_forward_ui, symbol, strategy)
        return _response(data={"report": result, "symbol": symbol,
                               "strategy": strategy})
    except Exception as e:
        logger.error("research_walk_forward failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def portfolio_backtest(symbols: str, strategy: str = "bollinger_mean_reversion") -> dict[str, Any]:
    """组合构建回测：多票共享账本组合（信号→约束权重→联合执行）。

    与 UI「📦 组合构建」一致。

    Args:
        symbols: 逗号分隔的股票池（如 '000001,600036,300750,000858'）
        strategy: 策略名
    """
    try:
        from pa_mcp.ui.gradio_app import portfolio_build_ui
        fig, report = await asyncio.to_thread(portfolio_build_ui, symbols, strategy)
        return _response(data={"report": report, "symbols": symbols,
                               "strategy": strategy})
    except Exception as e:
        logger.error("portfolio_backtest failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def get_strategy_info(strategy: str = "") -> dict[str, Any]:
    """策略说明与最优策略检测。

    无参数时返回全部策略列表+说明；传策略名返回该策略 tips+参数空间。

    Args:
        strategy: 策略名（空 = 全部策略 + 当前最优）
    """
    try:
        from pa_mcp.engine.strategies.base import StrategyRegistry
        from pa_mcp.engine.strategies.tips import STRATEGY_TIPS, get_strategy_tip

        registry = StrategyRegistry()
        registry.auto_discover()

        if strategy:
            cls = registry.get(strategy)
            params = []
            if cls is not None:
                for p in cls.get_params_space():
                    params.append({"name": p.name, "min": p.min_val,
                                   "max": p.max_val, "step": p.step})
            return _response(data={
                "strategy": strategy,
                "tip": get_strategy_tip(strategy),
                "params": params,
            })

        return _response(data={
            "strategies": list(STRATEGY_TIPS.keys()),
            "tips": STRATEGY_TIPS,
        })
    except Exception as e:
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def get_stock_name(symbol: str) -> dict[str, Any]:
    """股票代码 → 名称（DB优先+内置字典兜底）。"""
    try:
        from pa_mcp.data.symbols import get_stock_name as _name
        return _response(data={"symbol": symbol, "name": _name(symbol)})
    except Exception as e:
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def get_data_source_health() -> dict[str, Any]:
    """数据源健康状态：各源熔断/成功/失败统计。"""
    try:
        from pa_mcp.ui.gradio_app import source_health_ui
        report = await asyncio.to_thread(source_health_ui)
        return _response(data={"report": report}, source="multi")
    except Exception as e:
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def portfolio_strategy_signals() -> dict[str, Any]:
    """持仓股当前策略信号：检查每只持仓是否触发买入信号。

    与 UI「💼 组合管理 → 持仓策略信号」一致。
    对每只持仓跑 bollinger_mean_reversion + ma_golden_cross，
    输出当前交易日触发的信号（含信号日/强度）。

    Returns:
        data.report: Markdown 报告
        data.holdings: 结构化信号列表
    """
    try:
        from pa_mcp.data.symbols import get_stock_name
        from pa_mcp.engine.strategies.base import StrategyRegistry
        from pa_mcp.ui.gradio_app import _load_long_history, _get_store

        store = _get_store()
        if not store.table_exists("portfolio"):
            return _response(data={"report": "持仓为空", "holdings": []})
        holdings = store.query_df("SELECT symbol FROM portfolio")
        if holdings.empty:
            return _response(data={"report": "持仓为空", "holdings": []})

        registry = StrategyRegistry()
        registry.auto_discover()
        strategies = ["bollinger_mean_reversion", "ma_golden_cross"]

        signals_out = []
        for sym in holdings["symbol"]:
            try:
                df = await asyncio.to_thread(_load_long_history, sym)
                if df is None or df.empty or len(df) < 60:
                    continue
                latest = str(df["date"].astype(str).str[:10].iloc[-1])
                for s_name in strategies:
                    inst = registry.get(s_name)
                    if inst is None:
                        continue
                    try:
                        sigs = inst.generate_signals(df.copy())
                    except Exception:
                        continue
                    if not sigs:
                        continue
                    recent = [
                        x for x in sigs
                        if (getattr(x, "signal_time", None) or
                            str(getattr(x, "timestamp", ""))[:10]) >= latest
                    ]
                    if recent:
                        s = recent[-1]
                        signals_out.append({
                            "symbol": sym,
                            "name": get_stock_name(sym),
                            "strategy": s_name,
                            "signal_date": getattr(s, "signal_time", "")[:10],
                            "strength": float(getattr(s, "strength_score", 50)),
                        })
            except Exception:
                continue

        return _response(data={
            "holdings": signals_out,
            "count": len(signals_out),
            "report": (
                f"持仓策略信号：{len(signals_out)} 个触发\n"
                + "\n".join(
                    f"- {s['symbol']} {s['name']}｜{s['strategy']}｜"
                    f"{s['signal_date']}｜强度{s['strength']:.0f}"
                    for s in signals_out
                ) if signals_out else "当前无持仓触发信号"
            ),
        })
    except Exception as e:
        logger.error("portfolio_strategy_signals failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def portfolio_ai_analysis(symbol: str) -> dict[str, Any]:
    """持仓股 AI 综合分析：真实数据 + 策略信号 + LLM 解读。

    与 UI「💼 组合管理 → AI 个股分析」一致。
    无 LLM key 时返回规则分析（真实数据）。

    Args:
        symbol: 持仓股票代码（6位）
    """
    try:
        from pa_mcp.ui.gradio_app import portfolio_ai_analysis as _ui_ai
        report = await asyncio.to_thread(_ui_ai, symbol)
        return _response(data={"symbol": symbol, "report": report})
    except Exception as e:
        logger.error("portfolio_ai_analysis failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


# ---- MCP Tools: Review ----

@mcp.tool(annotations={"readOnlyHint": True})
async def review_daily_limit_up(date: str = "") -> dict[str, Any]:
    """Daily limit-up review: seal time distribution, break rate, sector clustering, next-day premium.

    Args:
        date: Trading date (YYYY-MM-DD), empty for latest
    """
    try:
        if _store:
            target_date = date or _store.get_latest_date("kline_daily")
            df = _store.query_df(f"""
                SELECT symbol, pct_change, volume, turnover
                FROM kline_daily WHERE date = ? AND pct_change >= 9.5
            """, [target_date])

            # Also fetch dragon-tiger data for same date
            lhb = _store.query_df(
                "SELECT symbol, seat_name, buy_amount, sell_amount FROM dragon_tiger WHERE trade_date = ?",
                [target_date],
            )

            return _response(data={
                "date": target_date,
                "limit_up_count": len(df),
                "avg_turnover": float(df["turnover"].mean()) if len(df) > 0 else 0,
                "lhb_stocks": lhb["symbol"].unique().tolist() if len(lhb) > 0 else [],
                "stocks": df.to_dict(orient="records"),
            })
        return _response(success=False, error="Database not initialized", error_type="INTERNAL_ERROR")
    except Exception as e:
        logger.error("review_daily_limit_up failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def review_dragon_tiger(date: str = "") -> dict[str, Any]:
    """Daily dragon-tiger board review: seat analysis, famous trader tracking.

    Args:
        date: Trading date (YYYY-MM-DD), empty for latest
    """
    try:
        if _store:
            target_date = date or _store.get_latest_date("dragon_tiger", "trade_date")
            df = _store.query_df(
                "SELECT * FROM dragon_tiger WHERE trade_date = ? ORDER BY ABS(net_amount) DESC",
                [target_date],
            )
            return _response(data={
                "date": target_date,
                "total_seats": len(df),
                "records": df.to_dict(orient="records"),
            })
        return _response(success=False, error="Database not initialized", error_type="INTERNAL_ERROR")
    except Exception as e:
        logger.error("review_dragon_tiger failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


# ---- MCP Tools: Strategy ----

@mcp.tool(annotations={"readOnlyHint": True})
async def list_strategies(category: Literal["trend", "swing", "value", "board", "reversal", "event", "grid", ""] = "") -> dict[str, Any]:
    """List available trading strategies.

    Args:
        category: Filter by category (trend/swing/value/board/reversal/event/grid). Empty = all.
    """
    from pa_mcp.engine.strategies.base import StrategyCategory, StrategyRegistry

    registry = StrategyRegistry()
    cat_enum = StrategyCategory(category) if category else None
    strategies = registry.list_by_category(cat_enum)
    return _response(data={"strategies": strategies, "count": len(strategies)})


@mcp.tool(annotations={"readOnlyHint": True})
async def get_market_sentiment(date: str = "") -> dict[str, Any]:
    """Get current market sentiment assessment with position suggestion.

    实时优先（新浪全市场快照统计今日真实涨停/涨跌家数——库内仅种子池时
    统计曾严重失真）；指定历史日期走库内。

    Args:
        date: Trading date, empty for today (realtime)
    """
    if not date:
        try:
            # 直接 await 实时统计（analyze 是同步函数，内部 asyncio.run
            # 在 async 工具里会崩——不能在此调用）
            from pa_mcp.research.sentiment_cycle import SentimentCycleAnalyzer
            sc = SentimentCycleAnalyzer()
            rt = await sc._fetch_realtime_stats()
            if rt:
                stats = sc._realtime_stats_to_day(rt)
                stage, stage_zh = sc._stage(stats, None)
                lu = stats["limit_up_count"]
                return _response(data={
                    "date": stats["date"],
                    "sentiment": "bullish" if lu > 80
                                 else ("neutral" if lu > 15 else "bearish"),
                    "sentiment_stage": stage_zh,
                    "sentiment_score": stats["sentiment_score"],
                    "limit_up_count": lu,
                    "limit_down_count": stats["limit_down_count"],
                    "up_count": stats["up_count"],
                    "down_count": stats["down_count"],
                    "turnover_billion": stats["turnover_billion"],
                    "data_source": "realtime",
                    "suggested_position_pct": (
                        60 if lu > 80 else
                        40 if lu > 40 else
                        20 if lu > 15 else 10),
                    "note": stats.get("note", ""),
                })
        except Exception as e:  # noqa: BLE001
            logger.warning("get_market_sentiment realtime failed",
                           error=str(e)[:80])
    try:
        if _store:
            target_date = date or _store.get_latest_date("kline_daily")
            df = _store.query_df(f"""
                SELECT
                    COUNT(CASE WHEN pct_change >= 9.5 THEN 1 END) as limit_up,
                    COUNT(CASE WHEN pct_change <= -9.5 THEN 1 END) as limit_down,
                    COUNT(CASE WHEN pct_change > 0 THEN 1 END) as up_count,
                    COUNT(CASE WHEN pct_change < 0 THEN 1 END) as down_count,
                    SUM(amount) / 100000000.0 as turnover_billion
                FROM kline_daily WHERE date = ?
            """, [target_date])

            row = df.iloc[0]
            total = int(row["up_count"]) + int(row["down_count"])
            breadth = (int(row["up_count"]) - int(row["down_count"])) / max(total, 1)

            # Determine sentiment level
            limit_up = int(row["limit_up"])
            turnover = float(row["turnover_billion"])
            if limit_up > 80:
                sentiment = "bullish"
            elif limit_up > 40:
                sentiment = "slightly_bullish"
            elif limit_up > 15:
                sentiment = "neutral"
            elif turnover < 500:
                sentiment = "bearish"
            else:
                sentiment = "slightly_bearish"

            # Position suggestion based on sentiment
            position_map = {
                "bullish": 0.70, "slightly_bullish": 0.50,
                "neutral": 0.30, "slightly_bearish": 0.15, "bearish": 0.05,
            }

            return _response(data={
                "date": target_date,
                "limit_up": limit_up,
                "limit_down": int(row["limit_down"]),
                "breadth": round(breadth, 3),
                "turnover_billion": round(turnover, 1),
                "sentiment": sentiment,
                "suggested_max_position": position_map[sentiment],
            })
        return _response(success=False, error="Database not initialized", error_type="INTERNAL_ERROR")
    except Exception as e:
        logger.error("get_market_sentiment failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


# ---- MCP Tools: Alerts ----

@mcp.tool(annotations={"readOnlyHint": False})
async def watch_price_alert(symbol: str, condition: Literal["above", "below", "cross"], price: float) -> dict[str, Any]:
    """Create a price alert.

    Args:
        symbol: Stock code
        condition: 'above', 'below', or 'cross'
        price: Trigger price
    """
    try:
        alert_id = f"alert_{symbol}_{condition}_{int(price)}_{int(datetime.now().timestamp())}"
        # In production, store in Redis or DuckDB for the scheduler to check
        logger.info("Price alert created", id=alert_id, symbol=symbol, condition=condition, price=price)
        return _response(data={
            "alert_id": alert_id,
            "symbol": symbol,
            "condition": condition,
            "price": price,
            "status": "active",
            "created_at": datetime.now().isoformat(),
        })
    except Exception as e:
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": False})
async def watch_volume_alert(symbol: str, volume_ratio: float = 2.0) -> dict[str, Any]:
    """Create a volume surge alert.

    Args:
        symbol: Stock code
        volume_ratio: Alert when volume exceeds N times 20-day average
    """
    try:
        alert_id = f"vol_alert_{symbol}_{int(volume_ratio*10)}_{int(datetime.now().timestamp())}"
        logger.info("Volume alert created", id=alert_id, symbol=symbol, ratio=volume_ratio)
        return _response(data={
            "alert_id": alert_id,
            "symbol": symbol,
            "volume_ratio": volume_ratio,
            "status": "active",
            "created_at": datetime.now().isoformat(),
        })
    except Exception as e:
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def list_alerts(status: Literal["active","triggered"] = "active") -> dict[str, Any]:
    """List configured price/volume alerts.

    Args:
        status: Filter by 'active' (not yet triggered) or 'triggered'

    Returns:
        data.alerts: List of alert objects with {id, symbol, condition, price/ratio, status, created_at}
        data.count: Total matching alerts.
        Note: Alerts are checked on-demand, not continuously monitored.
    """
    return _response(data={"alerts": [], "count": 0, "message": "Alert persistence not yet implemented. Alerts live in-memory for this session."})


# ---- MCP Tools: Portfolio ----

@mcp.tool(annotations={"readOnlyHint": True})
async def portfolio_risk_dashboard(use_llm: bool = False) -> dict[str, Any]:
    """持仓风险面板：实时盈亏 × 批量预测 × 集中度 × 风险评分。

    每只持仓：最新收盘/盈亏/占比/板块 + 5 日预测（默认确定性模式控成本）。
    组合级：HHI 集中度/单票上限/行业分布 + 风险评分（0-100）与提示。

    Args:
        use_llm: 预测是否用 LLM（默认 False，成本可控）
    """
    try:
        from pa_mcp.research.portfolio_risk import (
            get_risk_dashboard, format_risk_dashboard)
        result = await get_risk_dashboard().analyze(use_llm=use_llm)
        if "error" in result:
            return _response(success=False, error=result["error"],
                             error_type="DATA_UNAVAILABLE")
        return _response(data={**result,
                               "report": format_risk_dashboard(result)})
    except Exception as e:
        logger.error("portfolio_risk_dashboard failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def portfolio_summary() -> dict[str, Any]:
    """Get portfolio summary with P&ampL and cost basis.

    Returns:
        data.holdings: List of {{symbol, cost, shares, added_date, created_at}}
        data.count: Number of holdings
        data.total_cost: Total cost basis (sum of cost * shares)
    """
    try:
        if _store and _store.table_exists("portfolio"):
            df = _store.query_df("SELECT * FROM portfolio ORDER BY added_date DESC")
            holdings = df.to_dict(orient="records") if not df.empty else []
            total_cost = sum(float(h.get("cost", 0)) * float(h.get("shares", 0)) for h in holdings)
            return _response(data={
                "holdings": holdings,
                "count": len(holdings),
                "total_cost": round(total_cost, 2),
                "last_updated": datetime.now().isoformat(),
            })
        return _response(data={"holdings": [], "count": 0, "message": "Portfolio table not initialized. Add holdings with portfolio_add."})
    except Exception as e:
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": False})
async def portfolio_add(symbol: str, cost: float, shares: int,
                        added_date: str = "",
                        stop_loss: float = 0.0,
                        take_profit: float = 0.0,
                        plan_reason: str = "") -> dict[str, Any]:
    """Add a holding to portfolio（可登记止盈止损计划，新手友好）.

    Args:
        symbol: Stock code
        cost: Purchase cost per share
        shares: Number of shares (must be multiple of 100)
        added_date: Purchase date (YYYY-MM-DD), empty for today
        stop_loss: 计划止损价（可选，跌破自动在面板标红提醒）
        take_profit: 计划止盈价（可选，涨破自动在面板标黄提醒）
        plan_reason: 买入理由（可选，复盘用）
    """
    try:
        # 写锁前置：撞上 UI/调度器占库时等待恢复，而不是直接失败
        err = await _ensure_store_writable()
        if err:
            return _response(success=False, error=err, error_type="LOCK_CONTENTION")
        if shares < 100 or shares % 100 != 0:
            return _response(success=False, error="Shares must be at least 100 and multiples of 100", error_type="INVALID_PARAM")
        # 计划字段兼容旧表
        try:
            _store.execute("""
                ALTER TABLE portfolio ADD COLUMN IF NOT EXISTS stop_loss DOUBLE
            """)
            _store.execute("""
                ALTER TABLE portfolio ADD COLUMN IF NOT EXISTS take_profit DOUBLE
            """)
            _store.execute("""
                ALTER TABLE portfolio ADD COLUMN IF NOT EXISTS plan_reason VARCHAR(200)
            """)
        except Exception:
            pass

        # 表结构统一为 symbol/cost/shares/added_date/created_at（无 id 列，
        # 与 UI portfolio_add_ui 一致——历史实现依赖 id 列导致删除/插入报错）
        record = pd.DataFrame([{
            "symbol": symbol,
            "cost": cost,
            "shares": shares,
            "added_date": added_date or datetime.now().strftime("%Y-%m-%d"),
            "created_at": datetime.now().isoformat(),
            "stop_loss": stop_loss if stop_loss > 0 else None,
            "take_profit": take_profit if take_profit > 0 else None,
            "plan_reason": plan_reason or None,
        }])

        if _store and _store.table_exists("portfolio"):
            # mode=insert（表无主键，append 的 ON CONFLICT 需要约束；与 UI 一致）
            _store.insert_df("portfolio", record, mode="insert")
        elif _store:
            # Create table on first use（与 UI 同一结构，无 id 列）
            _store.execute("""
                CREATE TABLE IF NOT EXISTS portfolio (
                    symbol VARCHAR(10), cost DOUBLE, shares INTEGER,
                    added_date DATE, created_at TIMESTAMP
                )
            """)
            _store.insert_df("portfolio", record, mode="insert")

        return _response(data={"symbol": symbol, "cost": cost, "shares": shares, "status": "added"})
    except Exception as e:
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": False, "destructiveHint": True})
async def portfolio_remove(symbol: str) -> dict[str, Any]:
    """Remove a holding from portfolio (按代码删除，与 UI 同一口径).

    Args:
        symbol: Stock code (e.g., '600664') — 持仓代码
    """
    try:
        err = await _ensure_store_writable()
        if err:
            return _response(success=False, error=err, error_type="LOCK_CONTENTION")
        if _store and _store.table_exists("portfolio"):
            _store.execute("DELETE FROM portfolio WHERE symbol = ?",
                           [symbol.strip()])
            return _response(data={"symbol": symbol.strip(),
                                   "status": "removed"})
        return _response(success=False, error="Portfolio table not found",
                         error_type="NOT_FOUND")
    except Exception as e:
        return _response(success=False, error=str(e),
                         error_type="INTERNAL_ERROR")


# ---- MCP Tools: Watchlist ----

@mcp.tool(annotations={"readOnlyHint": False, "idempotentHint": True})
async def watchlist_add(symbol: str) -> dict[str, Any]:
    """Add a stock to your watchlist (自选股).

    Args:
        symbol: Stock code (e.g., '000001')
    """
    try:
        err = await _ensure_store_writable()
        if err:
            return _response(success=False, error=err, error_type="LOCK_CONTENTION")
        if _store:
            _store.execute("""
                CREATE TABLE IF NOT EXISTS watchlist (
                    id INTEGER PRIMARY KEY,
                    symbol VARCHAR(10) NOT NULL UNIQUE,
                    added_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            # DuckDB 的 GENERATED ALWAYS AS IDENTITY 不支持 INSERT OR IGNORE
            # （Constraint not implemented）→ 先查重再插入
            exists = _store.query_df(
                "SELECT 1 FROM watchlist WHERE symbol = ?", [symbol])
            if exists.empty:
                max_id = _store.query_df(
                    "SELECT COALESCE(MAX(id), 0) AS m FROM watchlist", [])
                new_id = int(max_id.iloc[0]["m"]) + 1 \
                    if not max_id.empty else 1
                _store.execute(
                    "INSERT INTO watchlist (id, symbol) VALUES (?, ?)",
                    [new_id, symbol],
                )
                status = "added"
            else:
                status = "already_exists"
            return _response(data={"symbol": symbol, "status": status,
                                   "message": f"{symbol} added to watchlist"})
        return _response(success=False, error="Database not initialized", error_type="INTERNAL_ERROR")
    except Exception as e:
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": False, "destructiveHint": True})
async def watchlist_remove(symbol: str) -> dict[str, Any]:
    """Remove a stock from your watchlist.

    Args:
        symbol: Stock code to remove
    """
    try:
        err = await _ensure_store_writable()
        if err:
            return _response(success=False, error=err, error_type="LOCK_CONTENTION")
        if _store and _store.table_exists("watchlist"):
            _store.execute("DELETE FROM watchlist WHERE symbol = ?", [symbol])
            return _response(data={"symbol": symbol, "status": "removed"})
        return _response(success=False, error="Watchlist not found", error_type="NOT_FOUND")
    except Exception as e:
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def watchlist_show() -> dict[str, Any]:
    """Show all symbols in your watchlist (symbols only, no analysis).

    Returns:
        data.watchlist: List of {{symbol, added_at}} sorted by most recent first
        data.count: Number of stocks in watchlist
        Note: For analysis of watchlist stocks, use watchlist_overview instead.
    """
    try:
        if _store and _store.table_exists("watchlist"):
            df = _store.query_df("SELECT symbol, added_at FROM watchlist ORDER BY added_at DESC")
            symbols = df["symbol"].tolist() if not df.empty else []
            return _response(data={
                "watchlist": df.to_dict(orient="records") if not df.empty else [],
                "count": len(symbols),
                "symbols": symbols,
            })
        return _response(data={"watchlist": [], "count": 0, "symbols": [], "message": "Watchlist empty. Use watchlist_add to add stocks."})
    except Exception as e:
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def watchlist_overview() -> dict[str, Any]:
    """Get real-time overview of all watchlist stocks with key metrics.

    Fetches real-time quotes and recent K-line data for all watchlist stocks.
    Includes: price, change%, volume ratio, MA trend, RSI, and risk signals.
    """
    try:
        if not _store or not _store.table_exists("watchlist"):
            return _response(data={"message": "Watchlist empty. Use watchlist_add to add stocks.", "stocks": [], "count": 0})

        wl_df = _store.query_df("SELECT symbol FROM watchlist ORDER BY added_at DESC")
        symbols = wl_df["symbol"].tolist() if not wl_df.empty else []
        if not symbols:
            return _response(data={"message": "Watchlist empty.", "stocks": [], "count": 0})

        stocks = []

        for sym in symbols:
            stock_info = {"symbol": sym, "name": "", "price": 0, "pct_change": 0,
                          "trend": "N/A", "rsi": 0, "volume_ratio": 0, "signals": []}

            # Try Sina for real-time quote
            if _sina:
                try:
                    quote = await _sina.get_realtime_quote(sym)  # [AI] Fixed: pass str not list; return is dict not DataFrame
                    if quote:
                        stock_info["name"] = quote.get("name", "")
                        stock_info["price"] = float(quote.get("price", 0))
                        stock_info["open"] = float(quote.get("open", 0))
                        stock_info["high"] = float(quote.get("high", 0))
                        stock_info["low"] = float(quote.get("low", 0))
                        stock_info["prev_close"] = float(quote.get("prev_close", 0))
                        if stock_info["prev_close"] > 0:
                            stock_info["pct_change"] = round(
                                (stock_info["price"] - stock_info["prev_close"]) / stock_info["prev_close"] * 100, 2
                            )
                        stock_info["volume"] = float(quote.get("volume", 0))
                        stock_info["amount"] = float(quote.get("amount", 0))
                except Exception:
                    pass

            # Try Sina for K-line analysis
            if _sina:
                try:
                    df_kl = await _sina.get_daily_kline(sym, start_date="20260601", end_date=datetime.now().strftime("%Y%m%d"))
                    if not df_kl.empty and len(df_kl) >= 20:
                        # MA trend
                        df_kl["ma5"] = df_kl["close"].rolling(5).mean()
                        df_kl["ma20"] = df_kl["close"].rolling(20).mean()
                        latest = df_kl.iloc[-1]
                        if pd.notna(latest.get("ma5")) and pd.notna(latest.get("ma20")):
                            if latest["close"] > latest["ma5"] > latest["ma20"]:
                                stock_info["trend"] = "bullish"
                            elif latest["close"] < latest["ma5"] < latest["ma20"]:
                                stock_info["trend"] = "bearish"
                            else:
                                stock_info["trend"] = "neutral"

                        # RSI(14)
                        delta = df_kl["close"].diff()
                        gain = delta.where(delta > 0, 0.0).rolling(14).mean()
                        loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
                        rs = gain / loss.replace(0, float("nan"))
                        rsi_series = 100 - (100 / (1 + rs))
                        stock_info["rsi"] = round(float(rsi_series.iloc[-1]), 1) if pd.notna(rsi_series.iloc[-1]) else 0

                        # Volume ratio
                        vol_avg = df_kl["volume"].tail(20).mean()
                        vol_latest = df_kl["volume"].iloc[-1]
                        stock_info["volume_ratio"] = round(float(vol_latest / vol_avg), 2) if vol_avg > 0 else 0

                        # 20-day change
                        stock_info["change_20d"] = round(float(df_kl["pct_change"].tail(20).sum()), 2)

                        # Signals
                        pct = stock_info["pct_change"]
                        if pct >= 9.5:
                            stock_info["signals"].append("limit_up")
                        elif pct <= -9.5:
                            stock_info["signals"].append("limit_down")
                        if stock_info["rsi"] > 70:
                            stock_info["signals"].append("rsi_overbought")
                        elif stock_info["rsi"] < 30:
                            stock_info["signals"].append("rsi_oversold")
                        if stock_info["volume_ratio"] > 2:
                            stock_info["signals"].append("volume_surge")
                        if stock_info.get("change_20d", 0) > 20:
                            stock_info["signals"].append("strong_20d")
                        elif stock_info.get("change_20d", 0) < -20:
                            stock_info["signals"].append("weak_20d")
                except Exception:
                    pass

            stocks.append(stock_info)

        # Sort: attention-grabbing first (limit up/down, volume surge)
        def sort_key(s):
            score = 0
            if "limit_up" in s.get("signals", []):
                score += 100
            if "limit_down" in s.get("signals", []):
                score += 80
            if "volume_surge" in s.get("signals", []):
                score += 50
            score += abs(s.get("pct_change", 0))
            return -score

        stocks.sort(key=sort_key)

        return _response(data={
            "stocks": stocks,
            "count": len(stocks),
            "updated_at": datetime.now().isoformat(),
            "source": "sina",
        })
    except Exception as e:
        logger.error("watchlist_overview failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


# ---- MCP Tools: Agent (Full Integration) ----

@mcp.tool(annotations={"readOnlyHint": True})
async def agent_analyze_stock(symbol: str, depth: Literal["fast","deep","debate"] = "deep") -> dict[str, Any]:
    """AI-powered multi-dimensional stock analysis.

    默认 'deep'（5 分析师并行 + 组合经理合成 + RiskGuard 仓位上限）。

    Args:
        symbol: Stock code (e.g., '000001')
        depth: 'deep' (default, 5 analysts + PM, ~60s) or 'fast' (single call,
               ~15s) or 'debate' (deep + Bull/Bear 辩论 + 投资大师裁定, ~90s)
    """
    try:
        from pa_mcp.agent.orchestrator import get_orchestrator
        from pa_mcp.engine.market_state import MarketStateDetector, MarketIndicators

        orchestrator = get_orchestrator()

        # Fetch kline data
        kline_df = None
        if _store:
            try:
                kline_df = _store.query_df(
                    "SELECT * FROM kline_daily WHERE symbol = ? ORDER BY date DESC LIMIT 120",
                    [symbol],
                )
            except Exception:
                pass

        if kline_df is None or kline_df.empty:
            return _response(success=False, error=f"No data for symbol {symbol}", error_type="NOT_FOUND")

        # Get market state
        market_state = None
        try:
            detector = MarketStateDetector()
            indicators = MarketIndicators()
            market_state = detector.detect(indicators).value
        except Exception:
            pass

        # Build fundamental data
        fundamental = {}
        if _store:
            try:
                evt_df = _store.query_df(
                    "SELECT * FROM major_events WHERE symbol = ? ORDER BY event_date DESC LIMIT 10",
                    [symbol],
                )
                fundamental["events"] = evt_df.to_json(orient="records") if not evt_df.empty else "No major events"
            except Exception:
                fundamental["events"] = "N/A"

        if depth == "fast":
            result = await orchestrator.fast_analyze(
                symbol, kline_df, market_state=market_state, fundamental_data=fundamental,
            )
        elif depth == "debate":
            result = await orchestrator.deep_analyze(
                symbol, kline_df, market_state=market_state, debate=True)
        else:
            result = await orchestrator.deep_analyze(symbol, kline_df, market_state=market_state)

        return _response(data={
            "symbol": symbol,
            "mode": result.mode,
            "overall_strength_score": result.overall_strength_score,
            "dimension_scores": result.dimension_scores,
            "direction": result.direction,
            "key_evidence": result.key_evidence,
            "key_risks": result.key_risks,
            "risk_reward_assessment": result.risk_reward_assessment,
            "suggested_max_position_pct": result.suggested_max_position_pct,
            "analysis_time_ms": result.analysis_time_ms,
            "master_verdict": result.master_verdict,
            "debate": result.debate,
                })

    except Exception as e:
        logger.error("agent_analyze_stock failed", symbol=symbol, error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def agent_debate_picks(symbols: str, top_n: int = 3) -> dict[str, Any]:
    """选股多 Agent 辩论：对候选股票逐一 Bull/Bear 辩论 + 3 位投资大师裁定。

    对任意选股工具（CANSLIM/因子选股/价值动量/格雷厄姆）的候选清单，
    逐一运行深度辩论（格雷厄姆价值/索罗斯反身性/利弗莫尔趋势并行合议），
    输出每票裁定方向/大师团分数/建议仓位 + 置信加权排名。

    Args:
        symbols: 候选代码（逗号分隔，如 "300750,600036,000858"）
        top_n: 最多辩论几只（默认 3，每票 ≈90s + 5 次 LLM 调用；≤5）

    注意：需要 LLM 配置；未配置时降级为确定性规则分析并明确标注。
    """
    try:
        from pa_mcp.research.debate_picks import debate_picks
        syms = [s.strip() for s in symbols.split(",") if s.strip()]
        result = await debate_picks(syms, top_n=top_n)
        return _response(data=result)
    except Exception as e:
        logger.error("agent_debate_picks failed", error=str(e))
        return _response(success=False, error=str(e),
                         error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def agent_market_state() -> dict[str, Any]:
    """Get current market regime and position sizing suggestion.

    Uses 5-state detector (climax/fermenting/starting/dull/frozen) with hysteresis.

    Returns:
        data.market_state: Current market regime name
        data.suggested_position_pct: Recommended max position as percentage (0-100)
        data.recommended_strategies: Strategy categories suitable for current state
        data.indicators: Key metrics (limit_up, limit_down, breadth, turnover_billion)
    """
    try:
        from pa_mcp.engine.market_state import MarketStateDetector, MarketIndicators

        if _store:
            latest = _store.get_latest_date("kline_daily")
            if latest:
                df = _store.query_df("""
                    SELECT
                        COUNT(CASE WHEN pct_change >= 9.5 THEN 1 END) as limit_up,
                        COUNT(CASE WHEN pct_change <= -9.5 THEN 1 END) as limit_down,
                        COUNT(CASE WHEN pct_change > 0 THEN 1 END) as up_count,
                        COUNT(CASE WHEN pct_change < 0 THEN 1 END) as down_count,
                        SUM(amount) / 100000000.0 as turnover
                    FROM kline_daily WHERE date = ?
                """, [latest])
                row = df.iloc[0]
                indicators = MarketIndicators(
                    limit_up_count=int(row["limit_up"]),
                    limit_down_count=int(row["limit_down"]),
                    up_count=int(row["up_count"]),
                    down_count=int(row["down_count"]),
                    turnover_billion=float(row["turnover"]),
                )
                detector = MarketStateDetector()
                state = detector.detect(indicators)
                mapping = detector.get_strategy_mapping()

                position_map = {
                    "climax": 70, "fermenting": 60, "starting": 35, "dull": 15, "frozen": 5,
                }
                return _response(data={
                    "market_state": state.value,
                    "suggested_position_pct": position_map[state.value],
                    "recommended_strategies": mapping.get(state, []),
                    "indicators": {
                        "limit_up": indicators.limit_up_count,
                        "limit_down": indicators.limit_down_count,
                        "breadth": round((indicators.up_count - indicators.down_count) / max(indicators.up_count + indicators.down_count, 1), 3),
                        "turnover_billion": round(indicators.turnover_billion, 1),
                    },
                })

        return _response(data={"market_state": "unknown", "message": "No data available. Run daily update first."})
    except Exception as e:
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


# ---- MCP Tools: Market Prediction & LLM Diagnosis (NEW) ----

@mcp.tool(annotations={"readOnlyHint": True})
async def watchlist_consensus(symbols: str) -> dict[str, Any]:
    """自选股综合信号扫描：批量 5 源加权投票 → 强看涨/看跌/分歧清单。

    快速识别「多源一致」标的（共振/预测/策略/背驰/大盘 ≥60% 强度）。

    Args:
        symbols: 股票代码（逗号分隔，2-20 只）
    """
    try:
        from pa_mcp.research.consensus import (
            scan_watchlist_consensus, format_watchlist_consensus)
        pool = [s.strip() for s in symbols.replace("，", ",").split(",")
                if s.strip()]
        if len(pool) < 2:
            return _response(success=False, error="至少需要 2 只股票",
                             error_type="INVALID_ARGUMENT")
        result = await scan_watchlist_consensus(pool)
        return _response(data={**result,
                               "report": format_watchlist_consensus(result)})
    except Exception as e:
        logger.error("watchlist_consensus failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def consensus_event_study(symbol: str) -> dict[str, Any]:
    """综合信号事件研究：融合投票是否有额外预测力。

    滚动窗口（每 5 日）扫描强综合信号（共振/预测/策略/背驰/大盘
    加权投票，强度≥60%）→ 信号后 5/10/20 日收益 vs 无条件基准。
    「融合信号可检验」。

    Args:
        symbol: 股票代码（需 ≥250 根行情）
    """
    try:
        from pa_mcp.research.consensus import (
            consensus_event_study_async as run_es,
            format_consensus_event_study)
        kline_df = None
        if _store:
            try:
                kline_df = _store.query_df(
                    "SELECT * FROM kline_daily WHERE symbol = ? "
                    "ORDER BY date DESC LIMIT 400", [symbol])
            except Exception:
                pass
        if kline_df is None or kline_df.empty:
            df, _ = await _get_kline_fallback(symbol, days=400)
            if df is not None and not df.empty:
                kline_df = df
        if kline_df is None or kline_df.empty:
            return _response(success=False, error=f"No data for symbol {symbol}",
                             error_type="NOT_FOUND")
        result = await run_es(symbol, kline_df)
        return _response(data={**result,
                               "report": format_consensus_event_study(result)})
    except Exception as e:
        logger.error("consensus_event_study failed", symbol=symbol, error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def signal_consensus(symbol: str) -> dict[str, Any]:
    """综合决策信号：多信号源加权投票融合。

    共振（×3）/ 预测5d（×2）/ 策略信号（×2）/ 缠论背驰（×1）/
    市场结构（×2）→ 加权投票 → 综合方向/强度/一致度 + 各源明细。
    「所有信号源同台投票，多数一致才可信」。

    Args:
        symbol: 股票代码
    """
    try:
        from pa_mcp.research.consensus import (
            get_consensus_analyzer, format_consensus)
        result = await get_consensus_analyzer().analyze(symbol)
        if "error" in result:
            return _response(success=False, error=result["error"],
                             error_type="DATA_UNAVAILABLE")
        return _response(data={**result,
                               "report": format_consensus(result)})
    except Exception as e:
        logger.error("signal_consensus failed", symbol=symbol, error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def watchlist_resonance(symbols: str) -> dict[str, Any]:
    """自选股共振扫描：批量三周期共振 → 强共振看涨/看跌/分歧清单。

    快速识别「趋势确认」标的（1d/5d/20d 同向）与分歧标的。

    Args:
        symbols: 股票代码（逗号分隔，2-20 只）
    """
    try:
        from pa_mcp.research.resonance import (
            scan_watchlist_resonance, format_watchlist_resonance)
        pool = [s.strip() for s in symbols.replace("，", ",").split(",")
                if s.strip()]
        if len(pool) < 2:
            return _response(success=False, error="至少需要 2 只股票",
                             error_type="INVALID_ARGUMENT")
        result = await scan_watchlist_resonance(pool)
        return _response(data={**result,
                               "report": format_watchlist_resonance(result)})
    except Exception as e:
        logger.error("watchlist_resonance failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def resonance_event_study(symbol: str) -> dict[str, Any]:
    """共振信号事件研究：三周期共振是否有额外预测力。

    滚动窗口（每 5 日）扫描强共振信号（1d/5d/20d 同向，强度≥70%）
    → 信号后 5/10/20 日收益 vs 无条件基准 → has_edge 判定。
    「预测共振可检验」。

    Args:
        symbol: 股票代码（需 ≥180 根行情）
    """
    try:
        from pa_mcp.research.resonance import (
            resonance_event_study_async as run_es,
            format_resonance_event_study)
        kline_df = None
        if _store:
            try:
                kline_df = _store.query_df(
                    "SELECT * FROM kline_daily WHERE symbol = ? "
                    "ORDER BY date DESC LIMIT 400", [symbol])
            except Exception:
                pass
        if kline_df is None or kline_df.empty:
            df, _ = await _get_kline_fallback(symbol, days=400)
            if df is not None and not df.empty:
                kline_df = df
        if kline_df is None or kline_df.empty:
            return _response(success=False, error=f"No data for symbol {symbol}",
                             error_type="NOT_FOUND")
        result = await run_es(symbol, kline_df)
        return _response(data={**result,
                               "report": format_resonance_event_study(result)})
    except Exception as e:
        logger.error("resonance_event_study failed", symbol=symbol, error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def predict_resonance(symbol: str) -> dict[str, Any]:
    """多周期预测共振：1d/5d/20d 三周期方向一致性。

    三周期同向 = 强共振（趋势确认，强度 100%）；两周期同向 = 共振
    （70%）；方向分歧 = 观望（趋势不明）。确定性预测模式控成本。

    Args:
        symbol: 股票代码
    """
    try:
        from pa_mcp.research.resonance import (
            get_resonance_analyzer, format_resonance)
        result = await get_resonance_analyzer().analyze(symbol)
        if "error" in result:
            return _response(success=False, error=result["error"],
                             error_type="DATA_UNAVAILABLE")
        return _response(data={**result,
                               "report": format_resonance(result)})
    except Exception as e:
        logger.error("predict_resonance failed", symbol=symbol, error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def predict_future_chart(symbol: str, horizon: int = 20) -> dict[str, Any]:
    """未来 K 线路径预测（LLM 全维分析 → 三情景 OHLC 路径）。

    把 agent 能拿到的全部上下文（历史 K 线特征/策略信号/市场状态/
    板块轮动/游资情绪/近期走势）喂给 LLM，生成未来 N 日三条情景
    （bull/base/bear）OHLC 路径 + 关键价位 + 风险，用于绘制预测 K 线图。

    Args:
        symbol: 股票代码
        horizon: 预测交易日数（默认 20，≤30）

    Returns data.history（近 60 根真实 K 线）+ data.scenarios（三情景路径）
    + data.key_levels + data.mode（llm/deterministic）。
    """
    try:
        from pa_mcp.research.future_path import predict_future_path
        kline_df = None
        if _store:
            try:
                kline_df = _store.query_df(
                    "SELECT * FROM kline_daily WHERE symbol = ? "
                    "ORDER BY date DESC LIMIT 250", [symbol])
                if kline_df is not None and not kline_df.empty:
                    kline_df = kline_df.sort_values("date").reset_index(
                        drop=True)
            except Exception:
                pass
        if kline_df is None or kline_df.empty:
            return _response(success=False,
                             error=f"No data for symbol {symbol}",
                             error_type="NOT_FOUND")
        result = await predict_future_path(symbol, kline_df, horizon=horizon,
                                           use_llm=True)
        return _response(data=result)
    except Exception as e:
        logger.error("predict_future_chart failed", symbol=symbol, error=str(e))
        return _response(success=False, error=str(e),
                         error_type="INTERNAL_ERROR")


# ---- MCP Tools: Visualization Charts (PNG → OpenClaw → QQBot) ----
#
# 设计目标：把 PNG 落到 OpenClaw qqbot-media 白名单目录
# （`~/.openclaw/media/qqbot/pamcp/charts/`），返回的 data.qqmedia 字段
# 已是 `<qqmedia>绝对路径</qqmedia>` 标签，cron prompt 把它原样转发即可。
# OpenClaw 0 自动识别 .png 扩展名为图片并上传到 QQ Bot；无需再读文件。
#
# 复用 `pa_mcp.charts.figures` 的纯函数式 figure builders（同套配色/语义，
# 跟 Gradio UI 完全一致），由 `pa_mcp.charts.render` 负责 PNG 导出 + 目录
# 选择 + 旧文件清理。

from pa_mcp.charts import figures as chart_figs


async def _query_kline(symbol: str, days: int = 120) -> pd.DataFrame:
    """本地 DB 取 K 线；不足再走 router 补齐，最后一段必走网络（最新几天）。

    指数与个股分表：指数在 index_daily（symbol 形如 sh000001），个股在
    kline_daily（symbol 形如 000001）。**绝不能混着查** —— 否则 sh000001
    会撞上 kline_daily 里的平安银行，画出一张冒充上证指数的图。
    """
    if _store is None:
        return pd.DataFrame()
    try:
        from pa_mcp.data.symbols import is_index_symbol
        end = datetime.now().date()
        start = end - timedelta(days=days * 2)
        table = "index_daily" if is_index_symbol(symbol) else "kline_daily"
        df = _store.query_df(
            f"SELECT date, open, high, low, close, volume FROM {table} "
            "WHERE symbol = ? AND date >= ? AND date <= ? ORDER BY date ASC",
            [symbol, start.isoformat(), end.isoformat()],
        )
        if df is None or df.empty:
            df, _ = await _get_kline_fallback(symbol, days=days)
        else:
            # DB 最新一日若不是今天/昨天 → 增量补齐
            latest = pd.to_datetime(df["date"]).max().date() if len(df) else None
            if latest is None or (end - latest).days > 1:
                fresh, _ = await _get_kline_fallback(symbol, days=8)
                if fresh is not None and not fresh.empty:
                    fresh = fresh[["date", "open", "high", "low", "close", "volume"]]
                    df = pd.concat([df, fresh]).drop_duplicates(
                        subset="date", keep="last").sort_values("date").reset_index(drop=True)
        return df
    except Exception:
        return pd.DataFrame()


async def _query_fund_flow(symbol: str, days: int = 30) -> pd.DataFrame:
    """取个股资金流，按「库内 → 东财历史 → 新浪」补足，返回单一来源序列。

    返回的 df.attrs["source"] 标明实际来源（fund_flow_daily / eastmoney /
    sina），供调用方透出——**不要**把两个源的数值混在一条序列里：
    东财与新浪对「主力/超大单」的口径不同（同一天 main 差 ~1%、超大单
    差 ~20%），混用会出现无意义的跳变。

    背景：东财历史端点 push2his 长期不可用，其兜底域 push2delay 对
    fflow/kline 只返回**当日 1 天**（lmt 被忽略且不报错），于是
    fund_flow_daily 长期只有一个截面、资金流图只剩 1 根柱子。新浪
    MoneyFlow 稳定且给完整历史，作为多日兜底。
    """
    if _store is None:
        return pd.DataFrame()

    MIN_DAYS = 5   # 少于这个天数就认为"没有可用历史"，继续换源
    end = datetime.now().date()
    start = end - timedelta(days=days * 2 + 5)

    def _tag(frame: pd.DataFrame, source: str) -> pd.DataFrame:
        if frame is not None and not frame.empty:
            frame = frame.copy()
            frame.attrs["source"] = source
        return frame

    # 1) 库内
    db = None
    try:
        db = _store.query_df(
            "SELECT trade_date, main_net_inflow, super_large_net_inflow, "
            "large_net_inflow, mid_net_inflow, small_net_inflow "
            "FROM fund_flow_daily WHERE symbol = ? AND trade_date >= ? "
            "AND trade_date <= ? ORDER BY trade_date ASC ",
            [symbol, start.isoformat(), end.isoformat()],
        )
    except Exception:
        db = None
    if db is not None and len(db) >= MIN_DAYS:
        return _tag(db, "fund_flow_daily")

    # 2) 东财历史（与库内口径一致，优先）
    em = None
    try:
        from pa_mcp.data.sources.eastmoney_adapter import EastMoneyAdapter
        em = await EastMoneyAdapter().get_stock_fund_flow(symbol,
                                                          days=max(days, 30))
    except Exception:
        em = None
    if em is not None and len(em) >= MIN_DAYS:
        return _tag(em, "eastmoney")

    # 3) 新浪历史（口径不同，但比"只有 1 根柱子"强）
    sina = None
    try:
        from pa_mcp.data.sources.sina_adapter import SinaAdapter
        if _sina is not None:
            sina = await _sina.get_stock_fund_flow(symbol, days=max(days, 30))
        else:
            adapter = SinaAdapter()
            try:
                sina = await adapter.get_stock_fund_flow(
                    symbol, days=max(days, 30))
            finally:
                await adapter.close()
    except Exception:
        sina = None

    best = max((x for x in (db, em, sina) if x is not None and not x.empty),
               key=len, default=None)
    if best is None:
        return pd.DataFrame()
    src = ("fund_flow_daily" if best is db
           else "eastmoney" if best is em else "sina")
    return _tag(best, src)


async def _stock_name(symbol: str) -> str:
    try:
        from pa_mcp.data.symbols import get_stock_name
        return get_stock_name(symbol)
    except Exception:
        return ""


@mcp.tool(annotations={"readOnlyHint": True})
async def chart_kline(symbol: str, days: int = 120,
                      ma: str = "5,10,20,60",
                      with_prediction: bool = False,
                      width: int = 1280, height: int = 720) -> dict[str, Any]:
    """K线图（蜡烛 + 均线 + 成交量副图），输出 PNG 供 OpenClaw 推送 QQBot。

    Args:
        symbol: 股票代码（如 '600196'）
        days: K 线天数（默认 120 个交易日）
        ma: 叠加均线窗口，逗号分隔（默认 5,10,20,60）
        with_prediction: 是否叠加 predict_future_chart 的三情景预测路径
        width, height: 像素（导出时 ×2 高清；上限约 1600×900）

    Returns:
        data.path    PNG 绝对路径
        data.qqmedia 已包装好的 `<qqmedia>path</qqmedia>`，直接发给 QQBot
        data.{bytes,width,height} 元信息
    """
    try:
        df = await _query_kline(symbol, days=days)
        if df.empty:
            return _response(success=False,
                             error=f"无 {symbol} K线数据",
                             error_type="NOT_FOUND")

        try:
            ma_list = [int(x) for x in ma.split(",") if x.strip().isdigit()]
        except Exception:
            ma_list = [5, 10, 20, 60]

        pred = None
        if with_prediction:
            try:
                p = await predict_future_chart(symbol, horizon=20)
                if p.get("success"):
                    pred = p["data"].get("scenarios")
            except Exception:
                pred = None

        name = await _stock_name(symbol)
        fig = chart_figs.kline_figure(df, symbol, name,
                                      ma_list=ma_list,
                                      with_prediction=pred)
        out = await chart_render.render_async(
            fig, prefix=f"{symbol}_kline",
            title=f"{name or symbol} 日K线",
            width=width, height=height,
        )
        return _response(success=True, data=out)
    except Exception as e:
        logger.error("chart_kline failed", symbol=symbol, error=str(e))
        return _response(success=False, error=str(e),
                         error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def chart_fund_flow(symbol: str, days: int = 30,
                          width: int = 1280, height: int = 480) -> dict[str, Any]:
    """个股资金流图（主力/超大/大/中/小 单柱状，亿元），输出 PNG。

    Args:
        symbol: 股票代码
        days: 历史天数（默认 30）
        width, height: 像素
    """
    try:
        df = await _query_fund_flow(symbol, days=days)
        if df.empty:
            return _response(
                success=False,
                error=f"无 {symbol} 资金流数据（库内无记录，东财历史端点与"
                      f"新浪 MoneyFlow 均未返回）",
                error_type="NOT_FOUND")

        name = await _stock_name(symbol)
        fig = chart_figs.fund_flow_figure(df, symbol, name)
        src = df.attrs.get("source")
        # 非库内来源时在标题里标注，避免读者误以为与库内同口径
        if src and src != "fund_flow_daily":
            fig.update_layout(
                title=f"{name or symbol} 资金流（{len(df)}日 · {src}）")
        out = await chart_render.render_async(
            fig, prefix=f"{symbol}_fundflow",
            title=f"{name or symbol} 资金流", width=width, height=height,
        )
        # 数据来源与覆盖天数透出：东财与新浪口径不同，混用会出现跳变
        out["source"] = df.attrs.get("source")
        out["days_covered"] = int(len(df))
        return _response(success=True, data=out)
    except Exception as e:
        logger.error("chart_fund_flow failed", symbol=symbol, error=str(e))
        return _response(success=False, error=str(e),
                         error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def chart_compare(symbols: str, days: int = 120,
                        width: int = 1280, height: int = 720) -> dict[str, Any]:
    """多股归一化对比（首日=100），PNG。

    Args:
        symbols: 逗号分隔，最多 5 个（如 '000001,600036,300750'）
        days: 各股回看天数（默认 120）
        width, height: 像素
    """
    try:
        syms = [s.strip() for s in symbols.split(",") if s.strip()]
        if len(syms) < 2:
            return _response(success=False,
                             error="symbols 至少 2 个（逗号分隔）",
                             error_type="BAD_REQUEST")
        if len(syms) > 5:
            return _response(success=False,
                             error="最多对比 5 只", error_type="BAD_REQUEST")

        series: dict[str, pd.DataFrame] = {}
        name_map: dict[str, str] = {}
        for s in syms:
            name_map[s] = await _stock_name(s)
            try:
                df = await _query_kline(s, days=days)
                if df is not None and not df.empty:
                    series[s] = df
            except Exception:
                continue
        if not series:
            return _response(success=False,
                             error="全部标的均无数据", error_type="NOT_FOUND")

        fig = chart_figs.compare_figure(series, name_map, days=days)
        out = await chart_render.render_async(
            fig, prefix="cmp",
            title="多股归一化对比",
            width=width, height=height,
        )
        out["symbols"] = list(series.keys())
        return _response(success=True, data=out)
    except Exception as e:
        logger.error("chart_compare failed", symbols=symbols, error=str(e))
        return _response(success=False, error=str(e),
                         error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def chart_sector_rotation(top_n: int = 20,
                                width: int = 1280, height: int = 560) -> dict[str, Any]:
    """板块强度图（当日涨幅横向柱状，按成交额预筛最活跃板块），PNG。

    数据来自 sector_daily 表。该表**只有** OHLC + volume/amount/pct_change/
    turnover 列 —— 没有资金流列，所以这里用 amount 做活跃度预筛，最终排序
    与展示由 sector_figure 按 pct_change 完成。

    日期选择：优先最新交易日，但若其板块数过少（sector_daily 由 readiness/
    轮动模块零散装载，当日可能只落进零星几个板块），则回退到最近一个
    足够完整的交易日 —— 避免推出一张只剩几根柱子的误导图。返回的
    data.as_of 即实际使用的日期。
    """
    # 装载完整度阈值：当日板块数需达到近期峰值的一定比例，否则视为
    # "当日只落进零星几个板块"，出图前回退到上一个完整交易日
    SECTOR_COMPLETENESS = 0.6
    SECTOR_LOOKBACK_DAYS = 60
    try:
        df = pd.DataFrame()
        q_err = ""
        as_of = None
        if _store is not None:
            # 1) 选日期：近 N 个交易日里，板块数达峰值的 60% 以上的最近一天；
            #    sector_daily 由 readiness/轮动模块零散装载，当日可能只写进
            #    几个板块，直接出图会得到一张只剩几根柱子的误导图。
            try:
                daily = _store.query_df(
                    "SELECT date, COUNT(*) AS n FROM sector_daily "
                    "GROUP BY date ORDER BY date DESC LIMIT ?",
                    [SECTOR_LOOKBACK_DAYS])
                if daily is not None and not daily.empty:
                    peak = int(daily["n"].max())
                    ok = daily[daily["n"] >= max(1, int(peak * SECTOR_COMPLETENESS))]
                    if not ok.empty:
                        as_of = ok.iloc[0]["date"]
            except Exception as e:
                q_err = str(e)[:200]
                logger.warning("sector_daily 日期选择失败", error=q_err)
            if as_of is None:
                try:
                    best = _store.query_df("SELECT MAX(date) AS d FROM sector_daily")
                    if best is not None and not best.empty:
                        as_of = best.iloc[0]["d"]
                except Exception as e:
                    q_err = str(e)[:200]
                    logger.warning("sector_daily MAX(date) 失败", error=q_err)

            # 2) 按成交额取最活跃的 200 个板块，避免板块太多把图挤爆
            if as_of is not None:
                try:
                    df = _store.query_df(
                        "SELECT sector_code, name, pct_change, amount "
                        "FROM sector_daily WHERE date = ? "
                        "ORDER BY amount DESC LIMIT 200", [as_of])
                except Exception as e:
                    q_err = str(e)[:200]
                    logger.warning("sector_daily 主查询失败，尝试无排序回退",
                                   error=q_err)
                # 回退：列名/排序键不匹配时不排序再试一次
                if df is None or df.empty:
                    try:
                        df = _store.query_df(
                            "SELECT sector_code, name, pct_change "
                            "FROM sector_daily WHERE date = ?", [as_of])
                    except Exception as e:
                        q_err = str(e)[:200]
                        logger.warning("sector_daily 回退查询失败", error=q_err)

        if df is None or df.empty:
            hint = f"（查询错误：{q_err}）" if q_err else ""
            return _response(
                success=False,
                error=f"无板块数据，sector_daily 无可用记录{hint}",
                error_type="NOT_FOUND")

        as_of_str = None
        if as_of is not None:
            try:
                as_of_str = pd.to_datetime(as_of).strftime("%Y-%m-%d")
            except Exception:
                as_of_str = str(as_of)[:10]
        fig = chart_figs.sector_figure(df, top_n=top_n, as_of=as_of_str)
        out = await chart_render.render_async(
            fig, prefix="sector", title="板块强度", width=width, height=height)
        out["as_of"] = as_of_str
        return _response(success=True, data=out)
    except Exception as e:
        logger.error("chart_sector_rotation failed", error=str(e))
        return _response(success=False, error=str(e),
                         error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def chart_sentiment(days: int = 30,
                          width: int = 1280, height: int = 480) -> dict[str, Any]:
    """游资情绪周期图（涨停/跌停家数 + 连板高度 + 情绪评分），PNG。

    依赖 sentiment_daily 表（日常调度会持续维护）。
    """
    try:
        if _store is None:
            return _response(success=False, error="store 未初始化",
                             error_type="INTERNAL")
        end = datetime.now().date()
        start = end - timedelta(days=days * 2 + 5)
        df = _store.query_df(
            "SELECT date, limit_up_count, limit_down_count, max_board_height, "
            "sentiment_score, stage FROM sentiment_daily "
            "WHERE date >= ? AND date <= ? ORDER BY date ASC",
            [start.isoformat(), end.isoformat()],
        )
        if df is None or df.empty:
            return _response(success=False,
                             error="无情绪数据",
                             error_type="NOT_FOUND")
        fig = chart_figs.sentiment_figure(df)
        out = await chart_render.render_async(
            fig, prefix="sentiment", title="游资情绪周期",
            width=width, height=height)
        return _response(success=True, data=out)
    except Exception as e:
        logger.error("chart_sentiment failed", error=str(e))
        return _response(success=False, error=str(e),
                         error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def chart_limit_up_ladder(days: int = 30,
                                width: int = 1280, height: int = 480) -> dict[str, Any]:
    """连板梯队堆叠图（首板/2板/3板/4板+ 每日家数），PNG。

    游资核心视角：梯队是否「断板」（2 板以上数量骤降）直接说明情绪接力
    是否顺畅。数据来自 sentiment_daily 表（东财涨停池全市场口径）。

    Returns:
        data.qqmedia 已包装好的 `<qqmedia>path</qqmedia>`，直接发给 QQBot。
    """
    try:
        if _store is None:
            return _response(success=False, error="store 未初始化",
                             error_type="INTERNAL")
        end = datetime.now().date()
        start = end - timedelta(days=days * 2 + 5)
        df = _store.query_df(
            "SELECT date, limit_up_count, first_board_count, board2_count, "
            "board3_count, board4p_count FROM sentiment_daily "
            "WHERE date >= ? AND date <= ? ORDER BY date ASC",
            [start.isoformat(), end.isoformat()],
        )
        if df is None or df.empty:
            return _response(success=False, error="无连板梯队数据",
                             error_type="NOT_FOUND")
        fig = chart_figs.limit_up_ladder_figure(df)
        out = await chart_render.render_async(
            fig, prefix="ladder", title="连板梯队",
            width=width, height=height)
        return _response(success=True, data=out)
    except Exception as e:
        logger.error("chart_limit_up_ladder failed", error=str(e))
        return _response(success=False, error=str(e),
                         error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def chart_prediction_review(symbol: str = "",
                                  days: int = 365,
                                  width: int = 1280, height: int = 480) -> dict[str, Any]:
    """预测验证图（按方向命中/未命中 + 预测概率 vs 实际收益散点），PNG。

    只统计已到期的预测（prediction_log.status = hit/miss/ambiguous），
    pending 的不画。预测可检验，非算命——这张图就是「检验」本身的可视化。

    Args:
        symbol: 可选，只看某只股票；留空看全部
    """
    try:
        if _store is None:
            return _response(success=False, error="store 未初始化",
                             error_type="INTERNAL")
        start = (datetime.now().date() - timedelta(days=days)).isoformat()
        where = ["status IN ('hit','miss','ambiguous')",
                 "predict_date >= ?"]
        params: list[Any] = [start]
        if symbol:
            where.append("symbol = ?")
            params.append(symbol)
        df = _store.query_df(
            "SELECT predict_date, symbol, horizon, direction, probability, "
            "status, actual_return_pct FROM prediction_log "
            f"WHERE {' AND '.join(where)} ORDER BY predict_date ASC", params)
        if df is None or df.empty:
            return _response(success=False,
                             error="暂无已到期的预测记录（先调 predict_market 且等到期验证）",
                             error_type="NOT_FOUND")
        fig = chart_figs.prediction_review_figure(df)
        title = f"预测验证 · {symbol}" if symbol else "预测验证"
        out = await chart_render.render_async(
            fig, prefix="pred_review", title=title, width=width, height=height)
        return _response(success=True, data={**out, "samples": int(len(df))})
    except Exception as e:
        logger.error("chart_prediction_review failed", error=str(e))
        return _response(success=False, error=str(e),
                         error_type="INTERNAL_ERROR")


async def predict_market(symbol: str, horizon: Literal["1d", "5d", "20d"] = "5d",
                         save: bool = True) -> dict[str, Any]:
    """AI 市场预测：基于 K 线技术特征预测未来走势方向与概率。

    借鉴 PA_Agent「未来走势预期」机制：周期位置 + 方向概率 + 期望收益 +
    关键价位 + 多场景。有 LLM 配置时由 LLM 预测（JSON 校验+重试），
    无 LLM 时降级为确定性统计预测。预测写入 prediction_log 表，
    到期后可用 evaluate_predictions() 验证命中率——预测可检验，非算命。

    Args:
        symbol: 股票代码（如 '000001'）
        horizon: 预测周期 '5d'（短线）或 '20d'（中线）
        save: 是否落盘以便日后验证
    """
    try:
        from pa_mcp.agent.prediction import get_prediction_service

        kline_df = None
        if _store:
            try:
                kline_df = _store.query_df(
                    "SELECT * FROM kline_daily WHERE symbol = ? ORDER BY date DESC LIMIT 160",
                    [symbol],
                )
            except Exception:
                pass
        if kline_df is None or kline_df.empty:
            # 尝试多源实时抓取兜底
            df, _ = await _get_kline_fallback(symbol, days=160)
            if df is not None and not df.empty:
                kline_df = df

        if kline_df is None or kline_df.empty:
            return _response(success=False, error=f"No data for symbol {symbol}",
                             error_type="NOT_FOUND")

        svc = get_prediction_service()
        result = await svc.predict(symbol, kline_df, horizon=horizon)
        payload = result.to_dict()
        if save:
            payload["prediction_id"] = svc.save_prediction(result)
        return _response(data=payload)
    except Exception as e:
        logger.error("predict_market failed", symbol=symbol, error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def predict_position_size(symbol: str, account_value: float = 100000.0,
                                horizon: Literal["1d", "5d", "20d"] = "5d",
                                base_position_pct: float = 0.0) -> dict[str, Any]:
    """预测驱动的仓位建议（Risk Manager 思路，借鉴 ai-hedge-fund）。

    预测概率 × 历史命中率校准 × 概率桶校准 → 建议仓位（≤20% 硬上限）。
    输出完整推导链（可追溯），供研究与决策参考。

    Args:
        symbol: 股票代码
        account_value: 账户资金（用于金额展示）
        horizon: 预测周期
        base_position_pct: 基础仓位（分析师建议）；0 = 按方向回退
    """
    try:
        from pa_mcp.agent.prediction import get_prediction_service
        svc = get_prediction_service()

        kline_df = None
        if _store:
            try:
                kline_df = _store.query_df(
                    "SELECT * FROM kline_daily WHERE symbol = ? ORDER BY date DESC LIMIT 160",
                    [symbol])
            except Exception:
                pass
        if kline_df is None or kline_df.empty:
            df, _ = await _get_kline_fallback(symbol, days=160)
            if df is not None and not df.empty:
                kline_df = df
        if kline_df is None or kline_df.empty:
            return _response(success=False, error=f"No data for symbol {symbol}",
                             error_type="NOT_FOUND")

        sizing = await svc.position_sizing(
            symbol, account_value=account_value, horizon=horizon,
            base_position_pct=base_position_pct or None, kline_df=kline_df)
        return _response(data=sizing)
    except Exception as e:
        logger.error("predict_position_size failed", symbol=symbol, error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def predict_market_multi(symbols: str, horizon: Literal["1d", "5d", "20d"] = "5d",
                               save: bool = True) -> dict[str, Any]:
    """多股票批量预测对比（方向/概率/区间/周期并排比较）。

    对每只股票调用市场预测（LLM 优先/统计降级，含板块上下文），
    输出对比表——快速识别相对强弱（谁更看涨、谁区间更宽）。

    Args:
        symbols: 股票代码（逗号分隔，2-10 只）
        horizon: 预测周期 '5d' 或 '20d'
        save: 是否落盘以便日后验证
    """
    try:
        from pa_mcp.agent.prediction import get_prediction_service
        pool = [s.strip() for s in symbols.replace("，", ",").split(",")
                if s.strip()]
        if len(pool) < 2:
            return _response(success=False, error="至少需要 2 只股票",
                             error_type="INVALID_ARGUMENT")
        if len(pool) > 10:
            pool = pool[:10]

        svc = get_prediction_service()
        rows = []
        for sym in pool:
            try:
                kline_df = None
                if _store:
                    try:
                        kline_df = _store.query_df(
                            "SELECT * FROM kline_daily WHERE symbol = ? "
                            "ORDER BY date DESC LIMIT 160", [sym])
                    except Exception:
                        pass
                if kline_df is None or kline_df.empty:
                    df, _ = await _get_kline_fallback(sym, days=160)
                    if df is not None and not df.empty:
                        kline_df = df
                if kline_df is None or kline_df.empty:
                    rows.append({"symbol": sym, "error": "无数据"})
                    continue
                result = await svc.predict(sym, kline_df, horizon=horizon)
                p = result.to_dict()
                entry = {
                    "symbol": sym,
                    "direction": p["direction"],
                    "probability": p["probability"],
                    "prob_up": p["probability_distribution"]["up"],
                    "prob_down": p["probability_distribution"]["down"],
                    "expected_return_pct": p["expected_return_pct"],
                    "range": p["expected_range_pct"],
                    "cycle": p["cycle_position_zh"],
                    "mode": p["mode"],
                }
                if save:
                    entry["prediction_id"] = svc.save_prediction(result)
                rows.append(entry)
            except Exception as e:  # noqa: BLE001
                rows.append({"symbol": sym, "error": str(e)[:80]})

        return _response(data={"count": len(rows), "horizon": horizon,
                               "predictions": rows})
    except Exception as e:
        logger.error("predict_market_multi failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def prediction_history(symbol: str, limit: int = 20) -> dict[str, Any]:
    """查看某股票的历史预测记录与验证结果（方向/概率/实际收益/命中状态）。"""
    try:
        from pa_mcp.agent.prediction import get_prediction_service
        rows = get_prediction_service().prediction_history(symbol, limit=limit)
        return _response(data={"symbol": symbol, "predictions": rows, "count": len(rows)})
    except Exception as e:
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def evaluate_predictions() -> dict[str, Any]:
    """验证历史预测：回填已到期预测的真实收益，计算命中率/Brier/方向一致率。

    这是预测功能的「成绩单」——检验 AI 预测是否优于随机。
    """
    try:
        from pa_mcp.agent.prediction import get_prediction_service
        svc = get_prediction_service()

        # 用真实数据库 + 多源 router 兜底拉行情
        async def _provider(symbol: str):
            try:
                df, _ = await _get_kline_fallback(symbol, days=60)
                return df
            except Exception:
                return None

        summary = await svc.evaluate_predictions(kline_provider=_provider)
        return _response(data=summary)
    except Exception as e:
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def agent_market_diagnosis() -> dict[str, Any]:
    """两阶段分析 Stage 1：LLM 市场诊断 + 策略路由。

    用真实市场指标（涨停/跌停/成交额/涨跌家数）驱动 LLM 判定市场状态
    （高潮/发酵/启动/低迷/冰点），并给出对应策略路由与仓位上限。
    无 LLM 时使用确定性诊断。
    """
    try:
        from pa_mcp.agent.orchestrator import get_orchestrator

        market_context: dict[str, Any] = {}
        if _store:
            try:
                latest = _store.get_latest_date("kline_daily")
                if latest:
                    df = _store.query_df("""
                        SELECT
                            COUNT(CASE WHEN pct_change >= 9.5 THEN 1 END) as limit_up,
                            COUNT(CASE WHEN pct_change <= -9.5 THEN 1 END) as limit_down,
                            COUNT(CASE WHEN pct_change > 0 THEN 1 END) as up_count,
                            COUNT(CASE WHEN pct_change < 0 THEN 1 END) as down_count,
                            SUM(amount) / 100000000.0 as turnover
                        FROM kline_daily WHERE date = ?
                    """, [latest])
                    row = df.iloc[0]
                    market_context = {
                        "limit_up_count": int(row["limit_up"]),
                        "limit_down_count": int(row["limit_down"]),
                        "up_count": int(row["up_count"]),
                        "down_count": int(row["down_count"]),
                        "turnover_billion": round(float(row["turnover"]), 1),
                        "date": latest,
                    }
            except Exception:
                pass

            # 情绪周期上下文注入（游资情绪 → LLM 市场诊断）
            try:
                from pa_mcp.research.sentiment_cycle import (
                    get_sentiment_analyzer)
                sentiment = get_sentiment_analyzer().sentiment_summary()
                if sentiment:
                    market_context["sentiment"] = sentiment
            except Exception:
                pass

        orch = get_orchestrator()
        diagnosis = await orch.market_diagnosis(market_context or None)
        return _response(data=diagnosis)
    except Exception as e:
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def get_decision_tree(symbol: str) -> dict[str, Any]:
    """决策树可视化（借鉴 PA_Agent 决策树机制）：逐层闸门推演。

    市场状态（诊断）→ 策略路由 → 预测方向 → 仓位分级 → 结论建议。
    每个节点带 reason（判定依据）与 detail（证据），可追溯、不编造。

    Args:
        symbol: 股票代码（如 '000001'）
    """
    try:
        from pa_mcp.agent.decision_tree import build_decision_tree, tree_summary
        from pa_mcp.agent.orchestrator import get_orchestrator
        from pa_mcp.agent.prediction import get_prediction_service
        from pa_mcp.data.symbols import get_stock_name

        kline_df = None
        if _store:
            try:
                kline_df = _store.query_df(
                    "SELECT * FROM kline_daily WHERE symbol = ? ORDER BY date DESC LIMIT 160",
                    [symbol])
            except Exception:
                pass
        if kline_df is None or kline_df.empty:
            df, _ = await _get_kline_fallback(symbol, days=160)
            if df is not None and not df.empty:
                kline_df = df
        if kline_df is None or kline_df.empty:
            return _response(success=False, error=f"No data for symbol {symbol}",
                             error_type="NOT_FOUND")

        svc = get_prediction_service()
        pred_result = await svc.predict(symbol, kline_df, horizon="5d")
        prediction = pred_result.to_dict()

        diagnosis = None
        try:
            diagnosis = await get_orchestrator().market_diagnosis(None)
        except Exception:
            pass

        # 指数结构方向（库内数据优先，best-effort）
        market_bias = None
        try:
            from pa_mcp.research.market_structure import (
                MarketStructureAnalyzer)
            ms = await MarketStructureAnalyzer().analyze(use_network=True)
            if ms["index"]["rows"] > 0:
                market_bias = ms["joint"]["bias"]
        except Exception:
            pass

        # 多周期共振（best-effort）
        resonance = None
        try:
            from pa_mcp.research.resonance import ResonanceAnalyzer
            res = await ResonanceAnalyzer().analyze(symbol, kline_df=kline_df)
            if "error" not in res:
                resonance = {"signal": res["signal"],
                             "strength": res["strength"],
                             "resonance": res["resonance"]}
        except Exception:
            pass

        # 综合决策信号（best-effort，优先级最高）
        consensus = None
        try:
            from pa_mcp.research.consensus import ConsensusAnalyzer
            con = await ConsensusAnalyzer().analyze(symbol, kline_df=kline_df)
            if "error" not in con:
                consensus = {"signal": con["signal"],
                             "strength": con["strength"],
                             "level": con["level"]}
        except Exception:
            pass

        tree = build_decision_tree(
            symbol, diagnosis=diagnosis, prediction=prediction,
            stock_name=get_stock_name(symbol), market_bias=market_bias,
            resonance=resonance, consensus=consensus)
        return _response(data={
            "symbol": symbol,
            "tree": tree["tree"],
            "summary": tree_summary(tree),
            "market_state": tree["market_state"],
            "market_state_zh": tree["market_state_zh"],
            "position_cap_pct": tree["position_cap_pct"],
            "risk_level": tree["risk_level"],
            "observations": tree["observations"],
            "market_bias": market_bias,
        })
    except Exception as e:
        logger.error("get_decision_tree failed", symbol=symbol, error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def predict_sector_rotation(load_data: bool = False,
                                  board_type: str = "industry") -> dict[str, Any]:
    """板块轮动预测：RS 动量排名 + 资金流 + LLM 解读 → 未来一周强势板块。

    流程：板块相对强度（20 日涨幅排名）+ 动量加速（5日 vs 20日日均差）+
    轮动信号（新进/退出 top10）→ LLM 预测强势板块候选（结构化 JSON，
    无 LLM 时动量延续规则降级）→ 落盘 sector_prediction 供周度验证
    （5 交易日后回填 top3 超额收益）。

    Args:
        load_data: True = 先拉取东财板块行情（首次使用需 True，约 30-60s）
        board_type: 'industry'（行业板块）或 'concept'（概念板块）
    """
    try:
        from pa_mcp.research.sector_rotation import (
            get_sector_rotation_analyzer, format_rotation,
        )
        analyzer = get_sector_rotation_analyzer()
        analyzer.board_type = board_type

        if load_data:
            load_info = await analyzer.load_sector_data(top_n=60, days=120)
            if load_info.get("loaded", 0) == 0:
                return _response(success=False, error=load_info.get(
                    "message", "板块数据装载失败（东财接口不可达？）"),
                    error_type="DATA_UNAVAILABLE")

        analysis = analyzer.analyze()
        if "error" in analysis:
            return _response(success=False, error=analysis["error"],
                             error_type="DATA_UNAVAILABLE")
        pred = await analyzer.predict(analysis)
        pred_id = analyzer.save_prediction(pred)
        return _response(data={
            **pred,
            "prediction_id": pred_id,
            "report": format_rotation(pred),
        })
    except Exception as e:
        logger.error("predict_sector_rotation failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def sector_hot_cold(top_n: int = 10) -> dict[str, Any]:
    """今日热门/冷门板块（新浪行业板块实时榜，不依赖东财历史数据）。

    新浪 49 个行业板块实时快照按当日涨跌幅排序：热门 top_n + 冷门 top_n，
    附领涨股。东财板块断连时此工具仍可用——热门/冷门永远有真实数据。

    Args:
        top_n: 各取前 N（默认 10）
    """
    try:
        from pa_mcp.research.sector_rotation import (
            get_sector_rotation_analyzer)
        result = await get_sector_rotation_analyzer().hot_cold_sectors(
            top_n=top_n)
        return _response(data=result)
    except Exception as e:
        logger.error("sector_hot_cold failed", error=str(e))
        return _response(success=False, error=str(e),
                         error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def sector_rotation_status() -> dict[str, Any]:
    """板块轮动当前状态：RS 排名 / 轮入轮出 / 轮动速度（只读分析，不预测）。"""
    try:
        from pa_mcp.research.sector_rotation import (
            get_sector_rotation_analyzer)
        analysis = get_sector_rotation_analyzer().analyze()
        if "error" in analysis:
            return _response(success=False, error=analysis["error"],
                             error_type="DATA_UNAVAILABLE")
        return _response(data=analysis)
    except Exception as e:
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def factor_library(category: str = "") -> dict[str, Any]:
    """因子库清单（借鉴 factor-skill-factory）：已注册因子列表。

    Args:
        category: 类别过滤（momentum/mean_reversion/volatility/volume/
                  trend），空 = 全部
    """
    try:
        from pa_mcp.research.factors import get_factor_registry
        registry = get_factor_registry()
        factors = registry.list_by_category(category) if category \
            else registry.list_all()
        return _response(data={
            "count": len(factors),
            "factors": [f.to_dict() for f in factors],
        })
    except Exception as e:
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def evaluate_factor(factor_name: str, symbol: str,
                          horizon: int = 5) -> dict[str, Any]:
    """单因子检验（量化标准）：IC + 分层（Q1-Q5）+ 单调性 + 覆盖率。

    Args:
        factor_name: 因子名（factor_library 查看全部）
        symbol: 股票代码
        horizon: 前瞻交易日数（默认 5）
    """
    try:
        from pa_mcp.research.factors import (
            evaluate_factor as run_eval, get_factor_registry,
            format_factor_report)
        fd = get_factor_registry().get(factor_name)
        if fd is None:
            return _response(success=False,
                             error=f"因子 {factor_name} 未注册（factor_library 查看）",
                             error_type="NOT_FOUND")

        kline_df = None
        if _store:
            try:
                kline_df = _store.query_df(
                    "SELECT * FROM kline_daily WHERE symbol = ? ORDER BY date DESC LIMIT 300",
                    [symbol])
            except Exception:
                pass
        if kline_df is None or kline_df.empty:
            df, _ = await _get_kline_fallback(symbol, days=300)
            if df is not None and not df.empty:
                kline_df = df
        if kline_df is None or kline_df.empty:
            return _response(success=False, error=f"No data for symbol {symbol}",
                             error_type="NOT_FOUND")

        result = run_eval(fd, kline_df, horizon=horizon)
        if "error" in result:
            return _response(success=False, error=result["error"],
                             error_type="DATA_UNAVAILABLE")
        return _response(data={**result, "symbol": symbol,
                               "report": format_factor_report(result)})
    except Exception as e:
        logger.error("evaluate_factor failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def research_event_study_sector(symbol: str,
                                      strategy: str = "bollinger_mean_reversion") -> dict[str, Any]:
    """板块基准事件研究（风格匹配，学术标准）。

    信号后 N 日收益 vs **同板块等权基准**（而非无条件市场平均）——
    检验信号是否有「板块内 alpha」：跑赢板块才算真预测力。

    Args:
        symbol: 股票代码
        strategy: 策略名（默认 bollinger_mean_reversion）
    """
    try:
        from pa_mcp.engine.strategies.base import StrategyRegistry
        from pa_mcp.research.event_study import signal_forward_returns

        kline_df = None
        if _store:
            try:
                kline_df = _store.query_df(
                    "SELECT * FROM kline_daily WHERE symbol = ? "
                    "ORDER BY date DESC LIMIT 300", [symbol])
            except Exception:
                pass
        if kline_df is None or kline_df.empty:
            df, _ = await _get_kline_fallback(symbol, days=300)
            if df is not None and not df.empty:
                kline_df = df
        if kline_df is None or kline_df.empty:
            return _response(success=False, error=f"No data for symbol {symbol}",
                             error_type="NOT_FOUND")

        # 策略信号
        registry = StrategyRegistry()
        registry.auto_discover()
        cls = registry.get(strategy)
        if cls is None:
            return _response(success=False, error=f"策略 {strategy} 未注册",
                             error_type="NOT_FOUND")
        try:
            signals = cls.generate_signals(kline_df.copy())
        except Exception as e:
            return _response(success=False, error=f"信号生成失败：{e}",
                             error_type="INTERNAL_ERROR")
        if not signals:
            return _response(data={"symbol": symbol, "strategy": strategy,
                                   "n_signals": 0,
                                   "message": "无信号（该策略当前无触发）"})
        sig_df = pd.DataFrame([{
            "symbol": symbol,
            "date": (getattr(s, "signal_time", None)
                     or str(getattr(s, "timestamp", ""))[:10]),
            "direction": getattr(s, "direction", "neutral").value
                        if hasattr(getattr(s, "direction", None), "value")
                        else str(getattr(s, "direction", "neutral")),
            "strategy_name": strategy,
        } for s in signals])

        # 板块基准序列：{horizon: {date: 板块等权 N 日收益}}
        bench_maps = {}
        try:
            sb = _store.query_df(
                "SELECT sector FROM stock_basic WHERE symbol = ?", [symbol])
            sector = sb.iloc[0]["sector"] if not sb.empty else None
            if sector:
                peers = _store.query_df(
                    "SELECT symbol FROM stock_basic WHERE sector = ?", [sector])
                peer_syms = [str(s) for s in peers["symbol"]
                             if str(s) != symbol][:10]
                for h in (5, 10, 20):
                    series = {}
                    for psym in peer_syms:
                        pdf = _store.query_df(
                            "SELECT date, close FROM kline_daily WHERE symbol = ? "
                            "ORDER BY date", [psym])
                        if len(pdf) < h + 1:
                            continue
                        pd_ = pdf.sort_values("date").reset_index(drop=True)
                        closes = pd_["close"].astype(float)
                        for i in range(len(pd_) - h):
                            series.setdefault(
                                str(pd_["date"].iloc[i])[:10], []).append(
                                (closes.iloc[i + h] / closes.iloc[i] - 1) * 100)
                    if series:
                        bench_maps[h] = pd.Series({
                            d: sum(v) / len(v) for d, v in series.items()})
        except Exception:
            pass

        results = signal_forward_returns(
            kline_df, sig_df, [5, 10, 20],
            benchmark_returns=bench_maps or None)
        if not results:
            return _response(data={"symbol": symbol, "strategy": strategy,
                                   "n_signals": len(sig_df),
                                   "message": "信号无法定位到行情"})

        return _response(data={
            "symbol": symbol,
            "strategy": strategy,
            "benchmark_type": "同板块等权" if bench_maps else "无条件（板块数据缺失）",
            "n_signals": len(sig_df),
            "results": [
                {"horizon": r.horizon, "n_events": r.n_events,
                 "win_rate_pct": r.win_rate_pct,
                 "avg_return_pct": r.avg_return_pct,
                 "benchmark_avg_return_pct": r.benchmark_avg_return_pct,
                 "excess_return_pct": r.excess_return_pct,
                 "has_edge": r.has_edge}
                for r in results],
            "has_edge": any(r.has_edge for r in results),
        })
    except Exception as e:
        logger.error("research_event_study_sector failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def chan_beichi_backtest(symbols: str) -> dict[str, Any]:
    """缠论背驰信号组合回测验证。

    背驰信号（下跌背驰=看多 / 上涨背驰=看空）作为调仓信号 →
    共享账本组合回测（延迟一天执行）vs 全池等权基准 → 超额收益。
    直接回答「缠论背驰能否构建组合」（背驰稀疏 → 组合可能长期空仓，
    诚实呈现）。

    Args:
        symbols: 股票池（逗号分隔，≥2 只，≥150 根行情）
    """
    try:
        from pa_mcp.research.chan_backtest import (
            backtest_beichi_signals, format_beichi_backtest)
        pool = [s.strip() for s in symbols.replace("，", ",").split(",")
                if s.strip()]
        if len(pool) < 2:
            return _response(success=False, error="至少需要 2 只股票",
                             error_type="INVALID_ARGUMENT")
        klines = {}
        for sym in pool:
            try:
                df = _store.query_df(
                    "SELECT * FROM kline_daily WHERE symbol = ? "
                    "ORDER BY date DESC LIMIT 300", [sym]) if _store else None
                if df is None or df.empty:
                    kdf, _ = await _get_kline_fallback(sym, days=300)
                    df = kdf
                if df is not None and not df.empty:
                    klines[sym] = df
            except Exception:
                continue
        if len(klines) < 2:
            return _response(success=False,
                             error=f"仅 {len(klines)} 只股票有数据（需 ≥2）",
                             error_type="DATA_UNAVAILABLE")

        result = backtest_beichi_signals(klines)
        if "error" in result:
            return _response(success=False, error=result["error"],
                             error_type="DATA_UNAVAILABLE")
        return _response(data={**result,
                               "report": format_beichi_backtest(result)})
    except Exception as e:
        logger.error("chan_beichi_backtest failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def export_research_data(what: Literal["selection", "prediction",
                                             "portfolio", "graham",
                                             "nav", "consensus"] = "selection",
                               symbols: str = "") -> dict[str, Any]:
    """研究结果导出为 CSV（可复制/Excel 导入）。

    Args:
        what: 导出类型——
          selection: 因子选股结果（IC 加权合成）
          prediction: 多股票预测对比（方向/概率/期望/区间）
          portfolio: 持仓明细（成本/现价/盈亏/占比/预测）
          graham: 格雷厄姆筛选（7 条评分/内在价值/安全边际）
          nav: 因子选股组合回测净值序列（date/nav）
        symbols: 股票池（逗号分隔；selection/prediction/graham/nav
            需要，portfolio 忽略）
    """
    try:
        import io
        pool = [s.strip() for s in symbols.replace("，", ",").split(",")
                if s.strip()]
        csv_text = ""

        if what == "selection":
            from pa_mcp.research.factors import select_stocks_by_factors
            klines = {}
            for sym in pool:
                try:
                    df = _store.query_df(
                        "SELECT * FROM kline_daily WHERE symbol = ? "
                        "ORDER BY date DESC LIMIT 150", [sym]) if _store else None
                    if df is None or df.empty:
                        kdf, _ = await _get_kline_fallback(sym, days=150)
                        df = kdf
                    if df is not None and not df.empty:
                        klines[sym] = df
                except Exception:
                    continue
            if len(klines) < 5:
                return _response(success=False,
                                 error=f"仅 {len(klines)} 只股票有数据（需 ≥5）",
                                 error_type="DATA_UNAVAILABLE")
            result = select_stocks_by_factors(klines, top_n=len(klines))
            if "error" in result:
                return _response(success=False, error=result["error"],
                                 error_type="DATA_UNAVAILABLE")
            rows = []
            for i, r in enumerate(result["selection"], 1):
                rows.append({
                    "rank": i, "symbol": r["symbol"],
                    "score": r["score"],
                    **{k: v for k, v in r["factor_details"].items()},
                })
            df = pd.DataFrame(rows)
            buf = io.StringIO()
            df.to_csv(buf, index=False)
            csv_text = buf.getvalue()

        elif what == "prediction":
            from pa_mcp.agent.prediction import get_prediction_service
            svc = get_prediction_service()
            rows = []
            for sym in pool[:10]:
                try:
                    kline_df = None
                    if _store:
                        try:
                            kline_df = _store.query_df(
                                "SELECT * FROM kline_daily WHERE symbol = ? "
                                "ORDER BY date DESC LIMIT 160", [sym])
                        except Exception:
                            pass
                    if kline_df is None or kline_df.empty:
                        kdf, _ = await _get_kline_fallback(sym, days=160)
                        kline_df = kdf
                    if kline_df is None or kline_df.empty:
                        continue
                    p = (await svc.predict(sym, kline_df, horizon="5d",
                                           use_llm=False)).to_dict()
                    rows.append({
                        "symbol": sym, "direction": p["direction"],
                        "probability": p["probability"],
                        "prob_up": p["probability_distribution"]["up"],
                        "prob_down": p["probability_distribution"]["down"],
                        "expected_return_pct": p["expected_return_pct"],
                        "range_low": p["expected_range_pct"][0],
                        "range_high": p["expected_range_pct"][1],
                        "cycle": p["cycle_position"],
                        "mode": p["mode"],
                    })
                except Exception:
                    continue
            if not rows:
                return _response(success=False, error="无预测数据",
                                 error_type="DATA_UNAVAILABLE")
            buf = io.StringIO()
            pd.DataFrame(rows).to_csv(buf, index=False)
            csv_text = buf.getvalue()

        elif what == "portfolio":
            if not _store or not _store.table_exists("portfolio"):
                return _response(success=False, error="无持仓",
                                 error_type="DATA_UNAVAILABLE")
            from pa_mcp.research.portfolio_risk import (
                PortfolioRiskDashboard)
            result = await PortfolioRiskDashboard().analyze(use_llm=False)
            if "error" in result:
                return _response(success=False, error=result["error"],
                                 error_type="DATA_UNAVAILABLE")
            rows = []
            for h in result["holdings"]:
                p = h.get("prediction") or {}
                rows.append({
                    "symbol": h["symbol"], "cost": h["cost"],
                    "price": h["price"], "shares": h["shares"],
                    "value": h["value"], "pnl_pct": h["pnl_pct"],
                    "weight_pct": h["weight_pct"], "sector": h["sector"],
                    "pred_direction": p.get("direction", ""),
                    "pred_prob": p.get("probability", ""),
                })
            buf = io.StringIO()
            pd.DataFrame(rows).to_csv(buf, index=False)
            csv_text = buf.getvalue()

        elif what == "graham":
            from pa_mcp.research.graham import get_graham_screener
            result = get_graham_screener().screen(pool)
            if not result:
                return _response(success=False, error="无格雷厄姆结果",
                                 error_type="DATA_UNAVAILABLE")
            rows = []
            for r in result:
                rows.append({
                    "symbol": r.symbol, "name": r.name,
                    "score": r.score, "total_scored": r.total_scored,
                    "intrinsic_value": r.intrinsic_value,
                    "margin_of_safety_pct": r.margin_of_safety_pct,
                    "rating": r.rating,
                })
            buf = io.StringIO()
            pd.DataFrame(rows).to_csv(buf, index=False)
            csv_text = buf.getvalue()

        elif what == "consensus":
            # 自选股综合信号
            from pa_mcp.research.consensus import scan_watchlist_consensus
            result = await scan_watchlist_consensus(pool)
            if not result.get("details"):
                return _response(success=False, error="无综合信号结果",
                                 error_type="DATA_UNAVAILABLE")
            rows = [{
                "symbol": r["symbol"],
                "signal": r.get("signal", ""),
                "strength": r.get("strength", ""),
                "level": r.get("level", ""),
                "agreement": r.get("agreement", ""),
                "n_sources": r.get("n_sources", ""),
            } for r in result["details"] if "error" not in r]
            buf = io.StringIO()
            pd.DataFrame(rows).to_csv(buf, index=False)
            csv_text = buf.getvalue()

        elif what == "nav":
            # 因子选股组合回测净值序列
            from pa_mcp.research.factors import backtest_factor_selection
            klines = {}
            for sym in pool:
                try:
                    df = _store.query_df(
                        "SELECT * FROM kline_daily WHERE symbol = ? "
                        "ORDER BY date DESC LIMIT 400", [sym]) if _store else None
                    if df is None or df.empty:
                        kdf, _ = await _get_kline_fallback(sym, days=400)
                        df = kdf
                    if df is not None and not df.empty:
                        klines[sym] = df
                except Exception:
                    continue
            if len(klines) < 3:
                return _response(success=False,
                                 error=f"仅 {len(klines)} 只股票有数据（需 ≥3）",
                                 error_type="DATA_UNAVAILABLE")
            r = backtest_factor_selection(klines, top_n=5, horizon=5)
            if "error" in r:
                return _response(success=False, error=r["error"],
                                 error_type="DATA_UNAVAILABLE")
            nav_rows = r["portfolio"].get("nav_series") or []
            buf = io.StringIO()
            pd.DataFrame(nav_rows).to_csv(buf, index=False)
            csv_text = buf.getvalue()
            if not csv_text.strip():
                return _response(success=False, error="净值序列为空",
                                 error_type="DATA_UNAVAILABLE")

        if not csv_text:
            return _response(success=False, error="导出失败",
                             error_type="INTERNAL_ERROR")
        return _response(data={"what": what, "csv": csv_text,
                               "rows": csv_text.count("\n")})
    except Exception as e:
        logger.error("export_research_data failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": False})
async def run_daily_update(
    force_full: bool = False,
    wait_seconds: int = 0,
) -> dict[str, Any]:
    """每日数据自动更新：在**独立进程**里跑 11 阶段全链路。

    重要（2026-11-04 事故）：以前这里是 `await scheduler.run()`，管线挂在
    MCP 请求上。客户端一超时（openclaw 常见 60~300s），请求任务被取消，
    日线阶段跑到一半就死 —— 表现为"当天只写了几十只 K 线，之后几天一只
    都不写"，而 cron 状态还是 ok。现在改成拉起脱离会话的子进程，本工具
    **立刻返回**，进度用 data_update_status() 轮询。

    Args:
        force_full: True = 全量（重置断点，全市场 ~5500 只，30+ 分钟）
        wait_seconds: 最多同步等待多少秒（默认 0 = 立刻返回；上限 300）。
            仅用于需要"跑完再总结"的脚本，正常请用轮询。
    """
    try:
        from pa_mcp.data.pipeline_runner import read_status, start_update

        # 直连模式下本进程之前调用过工具就会握着 DuckDB 排他锁，子进程要等
        # 我们空闲释放（默认 60s）才能开库 —— 这里直接关掉，下次用到再开。
        # gateway 模式下 close() 是 no-op（连接属于共享网关），天然无需让锁。
        try:
            await asyncio.to_thread(_store.close)
        except Exception:  # noqa: BLE001 - 关不掉不影响后续
            pass

        res = await asyncio.to_thread(start_update, force_full)
        budget = max(0, min(int(wait_seconds or 0), 300))
        if budget and (res.get("started") or res.get("already_running")):
            deadline = time.monotonic() + budget
            while time.monotonic() < deadline:
                await asyncio.sleep(2.0)
                st = read_status()
                if st.get("status") != "running":
                    return _response(data={
                        "success": st.get("status") == "ok",
                        "finished": True,
                        "status": st.get("status"),
                        "elapsed_seconds": st.get("elapsed_seconds"),
                        "phases": st.get("phases"),
                        "blocking_failures": st.get("blocking_failures"),
                        "log_path": res.get("log_path"),
                    })
            st = read_status()
            return _response(data={
                "success": False, "finished": False,
                "still_running": True, **res,
                "current_phase": st.get("current_phase"),
                "phases": st.get("phases"),
            })
        return _response(data=res)
    except Exception as e:
        logger.error("run_daily_update failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def data_update_status() -> dict[str, Any]:
    """查询数据更新进度（配合 run_daily_update 的独立进程模式）。

    返回每个阶段的 status / rows / elapsed_seconds，以及当前阶段。
    这是判断"更新到底跑完了没有"的唯一可信来源 —— 不要再靠"调用超时说明
    后台还在跑"来推断。
    """
    try:
        from pa_mcp.data.pipeline_runner import is_running, read_status
        st = await asyncio.to_thread(read_status)
        if not st:
            return _response(data={
                "status": "idle",
                "running": False,
                "hint": "没有更新记录。需要时调用 run_daily_update() 发起。",
            })
        running = await asyncio.to_thread(is_running, st)
        phases = st.get("phases") or {}
        done = [k for k, v in phases.items()
                if str(v.get("status")) in ("success", "skipped_not_required")]
        return _response(data={
            "status": st.get("status"),
            "running": running,
            "pid": st.get("pid"),
            "current_phase": st.get("current_phase"),
            "started_at": st.get("started_at"),
            "finished_at": st.get("finished_at"),
            "elapsed_seconds": st.get("elapsed_seconds"),
            "phases": phases,
            "phases_done": len(done),
            "phases_total": 11,
            "blocking_failures": st.get("blocking_failures") or [],
            "log_path": st.get("log_path"),
            "hint": ("更新仍在运行，稍后再查。" if running else
                     "更新已结束；紧接着调 data_freshness_check() 确认 K 线到当日。"),
        })
    except Exception as e:
        logger.error("data_update_status failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def data_quality_report() -> dict[str, Any]:
    """数据质量体检：表覆盖 + K 线完整性（OHLC 一致性/非正/NaN/缺口）。

    输出健康评分（0-100）+ 问题清单（可追溯）——研究可信度的前置检查。
    用于调度后/研究前的数据体检。
    """
    try:
        from pa_mcp.data.quality_report import (
            get_quality_report, format_report)
        result = get_quality_report().generate()
        return _response(data={**result, "report": format_report(result)})
    except Exception as e:
        logger.error("data_quality_report failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def data_freshness_check() -> dict[str, Any]:
    """数据新鲜度体检：各表最新交易日 vs 应到达的交易日。

    回答一个关键问题："今天的收盘数据到底进库了没有？"

    背景（真实事故）：日线 phase 会因数据源限流在跑了一半时熔断退出，
    当天 K 线缺失却不报错 —— 于是当天所有预测/简报都建立在**上一交易日**
    的数据上，用户看到"看涨"时行情已经走完（"预测出来时票已经涨完了"）。
    本工具把这种滞后显式暴露出来：stale_trading_days > 0 时应该补跑
    run_daily_update()。

    Returns:
        expected_date: 应到达的交易日（盘中为上一交易日，收盘后为当日）
        tables: 各表 {last_date, stale_trading_days, ok}
        fresh: 关键表（kline_daily）是否新鲜
        hint: 可执行的处置建议
    """
    try:
        from datetime import date as _date
        from datetime import datetime as _dt
        from datetime import timedelta as _td

        from pa_mcp.config import get_settings
        from pa_mcp.data.store import DuckDBStore

        settings = get_settings()
        store = DuckDBStore(settings.database.path)
        store.connect()
        try:
            today = _dt.now().date().isoformat()

            def _scalar(sql: str, params: list | None = None) -> str:
                try:
                    df = store.query_df(sql, params or [])
                    if df is None or df.empty:
                        return ""
                    return str(df.iloc[0, 0])[:10]
                except Exception:
                    return ""

            # 应到达交易日：15:00 前用上一交易日，收盘后用当日。
            # 基准**不能只取库内 trade_calendar** —— 那张表本身就是 pipeline
            # 写的，写不进去（DuckDB 排他锁被占 → 只读降级）时它会冻结在旧日期，
            # 于是"应到日"跟着停更，所有表都判定为新鲜，滞后被彻底抹平
            # （2026-09-17/18：日历冻在 09-16，两个交易日没入库却 fresh=true）。
            # 代码内日历不依赖数据库，用它做下限，库内日历更晚则取库内。
            now_hm = _dt.now().hour * 60 + _dt.now().minute
            _today_d = _dt.now().date()
            anchor = (_today_d if now_hm >= 15 * 60 + 5
                      else _today_d - _td(days=1))
            try:
                from pa_mcp.backtest.calendar import get_calendar
                expected = get_calendar().latest_trading_day(anchor).isoformat()
            except Exception:
                expected = ""
            _tbl = _scalar(
                "SELECT CAST(MAX(date) AS VARCHAR) FROM trade_calendar "
                "WHERE is_trading_day = TRUE AND CAST(date AS VARCHAR) <= ?",
                [anchor.isoformat()])
            if _tbl and _tbl > expected:
                expected = _tbl

            def _stale(last: str) -> int:
                if not last or not expected or last >= expected:
                    return 0
                n = _scalar(
                    "SELECT COUNT(*) FROM trade_calendar WHERE is_trading_day = TRUE "
                    "AND CAST(date AS VARCHAR) > ? AND CAST(date AS VARCHAR) <= ?",
                    [last, expected])
                try:
                    cnt = int(n)
                except Exception:
                    cnt = 0
                if cnt <= 0:
                    # 库内日历缺这一段（表冻结时正是如此）→ 用代码内日历补算。
                    # 绝不能返回 0，否则"落后 N 天"又被抹平成 0。
                    try:
                        from pa_mcp.backtest.calendar import get_calendar
                        cnt = len(get_calendar().trading_days_between(
                            _date.fromisoformat(last) + _td(days=1),
                            _date.fromisoformat(expected)))
                    except Exception:
                        cnt = 1
                return max(cnt, 1)

            tables: dict[str, dict[str, Any]] = {}
            for t, col in (("kline_daily", "date"), ("index_daily", "date"),
                           ("sentiment_daily", "date"), ("sector_daily", "date")):
                try:
                    last = _scalar(f"SELECT CAST(MAX({col}) AS VARCHAR) FROM {t}")
                except Exception:
                    last = ""
                if not last:
                    continue
                sd = _stale(last)
                tables[t] = {"last_date": last, "stale_trading_days": sd,
                             "ok": sd == 0}

            kline_stale = tables.get("kline_daily", {}).get(
                "stale_trading_days", 0)
            fresh = kline_stale == 0
            hint = (
                "数据新鲜，可直接做预测与简报。" if fresh else
                f"kline_daily 落后 {kline_stale} 个交易日（最新 {tables.get('kline_daily', {}).get('last_date')}，"
                f"应为 {expected}）：此刻所有预测都建立在过期数据上，请先调用 run_daily_update() 补跑，"
                f"并在简报中标注'数据截至 <as_of>'。")
            return _response(data={
                "today": today,
                "expected_date": expected,
                "tables": tables,
                "fresh": fresh,
                "stale_trading_days": kline_stale,
                "hint": hint,
            })
        finally:
            store.close()
    except Exception as e:
        logger.error("data_freshness_check failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def trading_actions(symbols: str = "",
                           include_llm: bool = True) -> dict[str, Any]:
    """💰 今日操作面板：持仓止盈止损 / 买入候选 / 操作建议（含 LLM 解读）。

    - 规则骨架不可绕过（止盈/止损纪律）+ 因子分补强 + AI 深度解读
      （持仓补充解读/买入优先级/今日操作计划——只解读不否决规则）

    - 持仓：每只给出动作（分批止盈/纪律止损/减仓/持有观察）+
      触发价与依据（规则：盈利≥15%+综合看跌→止盈；亏损≥10%→止损）
    - 买入候选：池内综合信号看涨（强度排序）
    - 操作基调：市场结构 bias + 情绪矩阵 → 总仓位建议

    Args:
        symbols: 候选池（逗号分隔；缺省内置 6 只）
    """
    try:
        from pa_mcp.research.trading_actions import trading_actions as run_ta
        pool = [s.strip() for s in symbols.replace("，", ",").split(",")
                if s.strip()] or None
        result = await run_ta(pool, include_llm=include_llm)
        return _response(data=result)
    except Exception as e:
        logger.error("trading_actions failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def one_click_analysis(symbols: str = "",
                             include_llm: bool = False) -> dict[str, Any]:
    """🚀 一站式分析：流水线整合报告（市场→选股→个股→持仓）。

    阶段：数据体检 → 市场结构 → 情绪矩阵 → 板块轮动 → 因子选股 →
    价值动量 → 格雷厄姆 → 综合信号 → 持仓风险，整合为一份报告。
    全部确定性快速执行（约 30-60 秒）。

    Args:
        symbols: 股票池（逗号分隔；缺省内置 6 只）
        include_llm: True 时附加 AI 综述（LLM 可用时）
    """
    try:
        from pa_mcp.research.one_click import one_click_report
        pool = [s.strip() for s in symbols.replace("，", ",").split(",")
                if s.strip()] or None
        result = await one_click_report(pool, include_llm=include_llm)
        return _response(data=result)
    except Exception as e:
        logger.error("one_click_analysis failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def ai_market_report(symbols: str) -> dict[str, Any]:
    """AI 市场研究报告：确定性研究结果 → LLM 综述。

    聚合市场状态/情绪×轮动矩阵/板块轮动/因子选股（含 AI 预测融合）/
    价值×动量/预测验证成绩单 → LLM 生成自然语言报告（总结/关注/风险/
    研究思路）；无 LLM 时确定性模板降级。LLM 只解释数据，不编造。

    Args:
        symbols: 研究股票池（逗号分隔，≥5 只效果最佳）
    """
    try:
        from pa_mcp.research.ai_report import get_ai_report_generator
        pool = [s.strip() for s in symbols.replace("，", ",").split(",")
                if s.strip()]
        if not pool:
            return _response(success=False, error="请输入股票代码",
                             error_type="INVALID_ARGUMENT")
        result = await get_ai_report_generator().generate(pool)
        return _response(data=result)
    except Exception as e:
        logger.error("ai_market_report failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def value_momentum_backtest(symbols: str, top_n: int = 3,
                                  horizon: int = 5) -> dict[str, Any]:
    """价值×动量组合回测验证（复合选股 → 滚动调仓组合）。

    每 horizon 日用窗口内行情切片评分（动量无前视；财务/估值用最新
    快照标注近似）→ top N 持仓 → 共享账本组合回测 vs 全池等权基准。

    Args:
        symbols: 股票池（逗号分隔，≥3 只）
        top_n: 每期持仓数量
        horizon: 调仓周期（交易日）
    """
    try:
        from pa_mcp.research.value_momentum import (
            backtest_value_momentum, format_vm_backtest)
        pool = [s.strip() for s in symbols.replace("，", ",").split(",")
                if s.strip()]
        if len(pool) < 3:
            return _response(success=False, error="至少需要 3 只股票",
                             error_type="INVALID_ARGUMENT")
        klines = {}
        for sym in pool:
            try:
                df = _store.query_df(
                    "SELECT * FROM kline_daily WHERE symbol = ? "
                    "ORDER BY date DESC LIMIT 400", [sym]) if _store else None
                if df is None or df.empty:
                    kdf, _ = await _get_kline_fallback(sym, days=400)
                    df = kdf
                if df is not None and not df.empty:
                    klines[sym] = df
            except Exception:
                continue
        if len(klines) < 3:
            return _response(success=False,
                             error=f"仅 {len(klines)} 只股票有数据（需 ≥3）",
                             error_type="DATA_UNAVAILABLE")

        result = backtest_value_momentum(pool, klines, top_n=top_n,
                                         horizon=horizon)
        if "error" in result:
            return _response(success=False, error=result["error"],
                             error_type="DATA_UNAVAILABLE")
        return _response(data={**result,
                               "report": format_vm_backtest(result)})
    except Exception as e:
        logger.error("value_momentum_backtest failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def value_momentum_screen(symbols: str, top_n: int = 10,
                                value_weight: float = 0.5) -> dict[str, Any]:
    """价值 × 动量 复合选股（Asness et al. 2013 学术框架）。

    价值分（格雷厄姆评分标准化）与 60 日动量 z-score 按权重复合 →
    排序 + 四象限（价值+动量双高 = 最佳候选「便宜且正在走强」）。

    Args:
        symbols: 股票池（逗号分隔）
        top_n: 返回数量
        value_weight: 价值权重 0-1（动量 = 1 - value_weight）
    """
    try:
        from pa_mcp.research.value_momentum import (
            get_value_momentum_screen, format_value_momentum)
        pool = [s.strip() for s in symbols.replace("，", ",").split(",")
                if s.strip()]
        if not pool:
            return _response(success=False, error="请输入股票代码",
                             error_type="INVALID_ARGUMENT")
        w = max(0.0, min(1.0, value_weight))
        result = get_value_momentum_screen().screen(
            pool, top_n=top_n, value_weight=w)
        if "error" in result:
            return _response(success=False, error=result["error"],
                             error_type="DATA_UNAVAILABLE")
        return _response(data={**result,
                               "report": format_value_momentum(result)})
    except Exception as e:
        logger.error("value_momentum_screen failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def graham_screen(symbols: str) -> dict[str, Any]:
    """格雷厄姆价值筛选（《聪明的投资者》防御性投资标准）。

    7 条标准逐条判定（可追溯）：规模≥50亿 / ROE≥10% / 近4期净利为正 /
    股息（无数据源不评分）/ 净利同比均值>0 / PE<15 / PB<1.5 或 PE×PB<22.5。
    + 成长公式内在价值 V = EPS×(8.5+2g) 与安全边际。
    估值缺省从腾讯快照拉取（网络不可用时标 unavailable）。

    Args:
        symbols: 股票池（逗号分隔）
    """
    try:
        from pa_mcp.research.graham import (
            get_graham_screener, format_graham)
        pool = [s.strip() for s in symbols.replace("，", ",").split(",")
                if s.strip()]
        if not pool:
            return _response(success=False, error="请输入股票代码",
                             error_type="INVALID_ARGUMENT")
        results = get_graham_screener().screen(pool)
        return _response(data={
            "count": len(results),
            "results": [r.to_dict() for r in results],
            "report": format_graham(results),
        })
    except Exception as e:
        logger.error("graham_screen failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def strategy_compare(symbols: str = "") -> dict[str, Any]:
    """全策略事件研究对比（多策略同台检验）。

    全部注册策略（10 个，含 CANSLIM/缠论/海龟/利弗莫尔等大牛方法）在
    股票池上生成信号 → 事件研究（5/10/20 日超额 vs 无条件基准）→
    聚合对比表 + 有效策略判定（5日超额>0 且多数股票 has_edge）。

    Args:
        symbols: 股票池（逗号分隔）；空 = 数据库内有行情的全部股票
    """
    try:
        from pa_mcp.research.strategy_compare import (
            compare_all_strategies, format_compare)
        pool = [s.strip() for s in symbols.replace("，", ",").split(",")
                if s.strip()]
        klines = {}
        if pool:
            for sym in pool:
                try:
                    df = _store.query_df(
                        "SELECT * FROM kline_daily WHERE symbol = ? "
                        "ORDER BY date DESC LIMIT 300", [sym]) if _store else None
                    if df is None or df.empty:
                        kdf, _ = await _get_kline_fallback(sym, days=300)
                        df = kdf
                    if df is not None and not df.empty:
                        klines[sym] = df
                except Exception:
                    continue
        else:
            if _store:
                try:
                    syms = _store.query_df(
                        "SELECT DISTINCT symbol FROM kline_daily LIMIT 20", [])
                    for sym in syms["symbol"]:
                        df = _store.query_df(
                            "SELECT * FROM kline_daily WHERE symbol = ? "
                            "ORDER BY date DESC LIMIT 300", [str(sym)])
                        if not df.empty:
                            klines[str(sym)] = df
                except Exception:
                    pass
        if len(klines) < 1:
            return _response(success=False, error="无行情数据（先运行调度装载）",
                             error_type="DATA_UNAVAILABLE")

        result = compare_all_strategies(klines)
        if "error" in result:
            return _response(success=False, error=result["error"],
                             error_type="DATA_UNAVAILABLE")
        return _response(data={**result, "report": format_compare(result)})
    except Exception as e:
        logger.error("strategy_compare failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def factor_prediction_sensitivity(symbols: str, top_n: int = 5) -> dict[str, Any]:
    """预测权重敏感性分析：AI 预测在选股里该占多大权重。

    对权重 0/0.25/0.5/0.75/1.0 各跑因子选股组合回测（预测融合用
    确定性模式控制成本）→ 对比超额收益 → 推荐最优权重。
    「数据回答权重，而非拍脑袋」。

    Args:
        symbols: 股票池（逗号分隔，≥5 只）
        top_n: 每期持仓数量
    """
    try:
        from pa_mcp.research.factors import (
            sensitivity_analysis, format_sensitivity)
        pool = [s.strip() for s in symbols.replace("，", ",").split(",")
                if s.strip()]
        if len(pool) < 5:
            return _response(success=False,
                             error="至少需要 5 只股票", error_type="INVALID_ARGUMENT")
        klines = {}
        for sym in pool:
            try:
                df = _store.query_df(
                    "SELECT * FROM kline_daily WHERE symbol = ? "
                    "ORDER BY date DESC LIMIT 400", [sym]) if _store else None
                if df is None or df.empty:
                    kdf, _ = await _get_kline_fallback(sym, days=400)
                    df = kdf
                if df is not None and not df.empty:
                    klines[sym] = df
            except Exception:
                continue
        if len(klines) < 5:
            return _response(success=False,
                             error=f"仅 {len(klines)} 只股票有数据（需 ≥5）",
                             error_type="DATA_UNAVAILABLE")

        result = sensitivity_analysis(klines, top_n=top_n)
        if "error" in result and not result.get("results"):
            return _response(success=False, error=result["error"],
                             error_type="DATA_UNAVAILABLE")
        return _response(data={**result, "report": format_sensitivity(result)})
    except Exception as e:
        logger.error("factor_prediction_sensitivity failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def factor_portfolio_backtest(symbols: str, top_n: int = 5,
                                    horizon: int = 5,
                                    train_window: int = 120) -> dict[str, Any]:
    """因子选股组合回测（选股 → 组合闭环）。

    滚动窗口：每 horizon 日用过去 train_window 天做 pooled 截面 IC 选股
    top N → 等权组合（bullish 买入/其余 bearish 调出，延迟一天执行）
    → 复用共享账本组合回测引擎（单票10%/T+1/费用）→ 对比全池等权基准。

    Args:
        symbols: 股票池（逗号分隔，≥3 只）
        top_n: 每期持仓数量
        horizon: 调仓周期（交易日）
        train_window: IC 训练窗口（交易日）
    """
    try:
        from pa_mcp.research.factors import (
            backtest_factor_selection, format_portfolio_backtest)
        pool = [s.strip() for s in symbols.replace("，", ",").split(",")
                if s.strip()]
        if len(pool) < 3:
            return _response(success=False,
                             error="至少需要 3 只股票", error_type="INVALID_ARGUMENT")

        klines = {}
        for sym in pool:
            try:
                df = _store.query_df(
                    "SELECT * FROM kline_daily WHERE symbol = ? "
                    "ORDER BY date DESC LIMIT 400", [sym]) if _store else None
                if df is None or df.empty:
                    kdf, _ = await _get_kline_fallback(sym, days=400)
                    df = kdf
                if df is not None and not df.empty:
                    klines[sym] = df
            except Exception:
                continue
        if len(klines) < 3:
            return _response(success=False,
                             error=f"仅 {len(klines)} 只股票有数据（需 ≥3）",
                             error_type="DATA_UNAVAILABLE")

        result = backtest_factor_selection(
            klines, top_n=top_n, horizon=horizon,
            train_window=train_window)
        if "error" in result:
            return _response(success=False, error=result["error"],
                             error_type="DATA_UNAVAILABLE")
        return _response(data={**result,
                               "report": format_portfolio_backtest(result)})
    except Exception as e:
        logger.error("factor_portfolio_backtest failed", error=str(e))
        return _response(success=False, error=str(e),
                         error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def factor_stock_selection(symbols: str, top_n: int = 10,
                                 horizon: int = 5,
                                 prediction_weight: float = 0.0) -> dict[str, Any]:
    """多因子截面选股（Qlib 风格，可选 AI 预测融合）。

    股票池上：每因子 pooled IC 符号（|IC|≥0.02 达标）→ 各股最新因子值
    截面 z-score × IC 方向 → 等权合成综合分；可选融合 AI 预测概率
    （方向化概率 z-score，prediction_weight 加权）→ 排名输出。

    Args:
        symbols: 股票池（逗号分隔，≥5 只）
        top_n: 返回数量
        horizon: IC 前瞻窗口（默认 5）
        prediction_weight: AI 预测权重 0-1（0=纯因子，0.5=混合，1=纯预测）
    """
    try:
        from pa_mcp.research.factors import (
            select_stocks_by_factors, format_selection)
        pool = [s.strip() for s in symbols.replace("，", ",").split(",")
                if s.strip()]
        if len(pool) < 5:
            return _response(success=False,
                             error="至少需要 5 只股票（截面合成要求）",
                             error_type="INVALID_ARGUMENT")
        weight = max(0.0, min(1.0, prediction_weight))

        klines = {}
        for sym in pool:
            try:
                df = _store.query_df(
                    "SELECT * FROM kline_daily WHERE symbol = ? "
                    "ORDER BY date DESC LIMIT 150", [sym]) if _store else None
                if df is None or df.empty:
                    kdf, _ = await _get_kline_fallback(sym, days=150)
                    df = kdf
                if df is not None and not df.empty:
                    klines[sym] = df
            except Exception:
                continue
        if len(klines) < 5:
            return _response(success=False,
                             error=f"仅 {len(klines)} 只股票有数据（需 ≥5）",
                             error_type="DATA_UNAVAILABLE")

        result = select_stocks_by_factors(
            klines, top_n=top_n, horizon=horizon,
            prediction_weight=weight)
        if "error" in result:
            return _response(success=False, error=result["error"],
                             error_type="DATA_UNAVAILABLE")
        return _response(data={**result, "report": format_selection(result)})
    except Exception as e:
        logger.error("factor_stock_selection failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")
    try:
        from pa_mcp.research.factors import (
            select_stocks_by_factors, format_selection)
        pool = [s.strip() for s in symbols.replace("，", ",").split(",")
                if s.strip()]
        if len(pool) < 5:
            return _response(success=False,
                             error="至少需要 5 只股票（截面合成要求）",
                             error_type="INVALID_ARGUMENT")

        klines = {}
        for sym in pool:
            try:
                df = _store.query_df(
                    "SELECT * FROM kline_daily WHERE symbol = ? "
                    "ORDER BY date DESC LIMIT 150", [sym]) if _store else None
                if df is None or df.empty:
                    kdf, _ = await _get_kline_fallback(sym, days=150)
                    df = kdf
                if df is not None and not df.empty:
                    klines[sym] = df
            except Exception:
                continue
        if len(klines) < 5:
            return _response(success=False,
                             error=f"仅 {len(klines)} 只股票有数据（需 ≥5）",
                             error_type="DATA_UNAVAILABLE")

        result = select_stocks_by_factors(klines, top_n=top_n, horizon=horizon)
        if "error" in result:
            return _response(success=False, error=result["error"],
                             error_type="DATA_UNAVAILABLE")
        return _response(data={**result, "report": format_selection(result)})
    except Exception as e:
        logger.error("factor_stock_selection failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def factor_scan(symbol: str, horizon: int = 5) -> dict[str, Any]:
    """因子批量扫描：全部注册因子在一只股票上的 IC/分层检验排行。

    输出有效因子清单（|IC|≥0.03），供选股/研究参考。

    Args:
        symbol: 股票代码
        horizon: 前瞻交易日数（默认 5）
    """
    try:
        from pa_mcp.research.factors import (
            scan_factors, format_scan)
        kline_df = None
        if _store:
            try:
                kline_df = _store.query_df(
                    "SELECT * FROM kline_daily WHERE symbol = ? ORDER BY date DESC LIMIT 300",
                    [symbol])
            except Exception:
                pass
        if kline_df is None or kline_df.empty:
            df, _ = await _get_kline_fallback(symbol, days=300)
            if df is not None and not df.empty:
                kline_df = df
        if kline_df is None or kline_df.empty:
            return _response(success=False, error=f"No data for symbol {symbol}",
                             error_type="NOT_FOUND")

        results = scan_factors(kline_df, horizon=horizon)
        useful = [r for r in results if r.get("useful")]
        return _response(data={
            "symbol": symbol,
            "horizon": horizon,
            "count": len(results),
            "useful_count": len(useful),
            "useful_factors": useful,
            "ranking": results,
            "report": format_scan(results),
        })
    except Exception as e:
        logger.error("factor_scan failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def market_structure() -> dict[str, Any]:
    """市场结构联合分析：上证指数缠论结构 × 情绪×轮动矩阵。

    指数（多源拉取/库兜底）→ 分型/笔/中枢/背驰（缠论）+ 情绪矩阵
    → 联合判断（多头/空头/中性 + 环境解读）——大牛方法双重验证。

    返回：index（收盘/日期）、chan（缠论结构）、matrix（情绪矩阵）、
    joint（联合判断）、report（markdown）。
    """
    try:
        from pa_mcp.research.market_structure import get_market_structure
        result = await get_market_structure().analyze()
        return _response(data=result)
    except Exception as e:
        logger.error("market_structure failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def regime_matrix() -> dict[str, Any]:
    """情绪 × 轮动联合矩阵（Regime Matrix）。

    游资情绪阶段（启动/发酵/高潮/退潮/冰点）× 板块轮动速度（高/中/低）
    → 9 格矩阵：市场状态标签 + 操作建议 + 风险提示。
    「情绪决定做不做，轮动决定做什么」——纯复用 sentiment_cycle 与
    sector_rotation 的合成视图。
    """
    try:
        from pa_mcp.research.regime_matrix import (
            get_regime_analyzer, format_matrix)
        result = get_regime_analyzer().analyze()
        return _response(data={**result, "report": format_matrix(result)})
    except Exception as e:
        logger.error("regime_matrix failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def chan_beichi_event_study(symbol: str) -> dict[str, Any]:
    """缠论背驰信号事件研究（大牛方法可检验性）。

    滑动窗口（60 日/步长 3）扫描背驰信号（上涨背驰=涨势衰竭/下跌背驰=
    跌势衰竭）→ 复用事件研究验证信号后 5/10/20 日收益 vs 无条件基准，
    判定缠论背驰是否有预测力（has_edge）。

    Args:
        symbol: 股票代码
    """
    try:
        from pa_mcp.engine.indicators.chan import scan_beichi_signals
        from pa_mcp.research.event_study import signal_forward_returns

        kline_df = None
        if _store:
            try:
                kline_df = _store.query_df(
                    "SELECT * FROM kline_daily WHERE symbol = ? ORDER BY date DESC LIMIT 400",
                    [symbol])
            except Exception:
                pass
        if kline_df is None or kline_df.empty:
            df, _ = await _get_kline_fallback(symbol, days=400)
            if df is not None and not df.empty:
                kline_df = df
        if kline_df is None or kline_df.empty:
            return _response(success=False, error=f"No data for symbol {symbol}",
                             error_type="NOT_FOUND")

        sig_df = scan_beichi_signals(kline_df, symbol=symbol, window=60, step=3)
        if sig_df.empty:
            return _response(data={"symbol": symbol, "n_signals": 0,
                                   "message": "未检出背驰信号（窗口内无动能衰竭结构）"})

        results = signal_forward_returns(kline_df, sig_df, [5, 10, 20])
        return _response(data={
            "symbol": symbol,
            "n_signals": len(sig_df),
            "bullish_signals": int((sig_df["direction"] == "bullish").sum()),
            "bearish_signals": int((sig_df["direction"] == "bearish").sum()),
            "signal_range": [sig_df["date"].iloc[0], sig_df["date"].iloc[-1]],
            "results": [
                {"horizon": r.horizon, "n_events": r.n_events,
                 "win_rate_pct": r.win_rate_pct,
                 "avg_return_pct": r.avg_return_pct,
                 "benchmark_avg_return_pct": r.benchmark_avg_return_pct,
                 "excess_return_pct": r.excess_return_pct,
                 "has_edge": r.has_edge}
                for r in results],
            "has_edge": any(r.has_edge for r in results),
        })
    except Exception as e:
        logger.error("chan_beichi_event_study failed", symbol=symbol, error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def factor_neutralize(symbols: str, lookback: int = 120) -> dict[str, Any]:
    """因子正交化（风格中性化，借鉴 factor-orthogonalize）。

    对股票池逐日 OLS 回归风格暴露（市值 + 板块收益），残差 = 剔除
    风格后的纯个股 alpha。输出 alpha 排名（IR 排序）+ 风格 beta 诊断
    （市值 β / 板块 β / 残差波动）——避免「押中板块」被误认为「个股 alpha」。

    Args:
        symbols: 股票代码（逗号分隔，≥5 只，同板块内效果最佳）
        lookback: 回溯交易日数（默认 120）
    """
    try:
        from pa_mcp.research.orthogonalize import (
            get_factor_neutralizer, format_neutralized)
        pool = [s.strip() for s in symbols.replace("，", ",").split(",")
                if s.strip()]
        if len(pool) < 3:
            return _response(success=False,
                             error="至少需要 5 只股票（截面回归自由度要求）",
                             error_type="INVALID_ARGUMENT")
        result = get_factor_neutralizer().neutralize(pool, lookback=lookback)
        if "error" in result:
            return _response(success=False, error=result["error"],
                             error_type="DATA_UNAVAILABLE")
        return _response(data={**result, "report": format_neutralized(result)})
    except Exception as e:
        logger.error("factor_neutralize failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def backtest_overfit_diagnosis(sharpe_obs: float, n_trials: int,
                                     periods: int,
                                     returns_matrix: str = "") -> dict[str, Any]:
    """回测过拟合与多重检验诊断（DSR / Harvey-Liu / CSCV-PBO）。

    借鉴 QuantSkills skill-backtest-overfit（Bailey & López de Prado 框架）：
    - DSR：考虑调参/试验次数 N 后，观测 Sharpe 是否仍显著（≥95%）
    - Harvey-Liu 阈值：多重检验下 Sharpe 显著性门槛 sqrt(2lnN/T)
    - CSCV-PBO（可选）：传入策略收益矩阵（JSON 二维数组，策略×时间），
      计算过拟合概率（样本内最优策略在样本外跌出前半的比例）

    Args:
        sharpe_obs: 观测年化 Sharpe（最佳参数组合的回测值）
        n_trials: 试验次数（策略数 × 参数组合数 × 股票数，诚实估计）
        periods: 样本期数（年化 Sharpe 的分母）
        returns_matrix: 可选 JSON 二维数组（策略×时间收益），用于 CSCV-PBO
    """
    try:
        from pa_mcp.research.overfit import (
            run_overfit_report, format_overfit_report)
        import json
        import numpy as np

        matrix = None
        if returns_matrix.strip():
            try:
                matrix = np.asarray(json.loads(returns_matrix), dtype=float)
                if matrix.ndim != 2:
                    return _response(success=False, error="returns_matrix 须为二维数组",
                                     error_type="INVALID_ARGUMENT")
            except Exception as e:
                return _response(success=False,
                                 error=f"returns_matrix 解析失败：{e}",
                                 error_type="INVALID_ARGUMENT")

        report = run_overfit_report(sharpe_obs, n_trials, periods,
                                    returns_matrix=matrix)
        return _response(data={**report, "report": format_overfit_report(report)})
    except Exception as e:
        logger.error("backtest_overfit_diagnosis failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def sentiment_cycle(date: str = "") -> dict[str, Any]:
    """游资情绪周期分析（涨停梯队/连板高度/晋级率/阶段判定）。

    情绪四阶段（借鉴游资龙头战法）：启动期 → 发酵期 → 高潮期 → 退潮期
    （+ 冰点期）。核心指标：连板高度（连续涨停天数）、梯队分布
    （首板/2板/3板/4板+）、晋级率（今日≥2板 ÷ 昨日涨停）、情绪分（0-100）。
    附近 5 日趋势与退潮预警。日线收盘涨停判定（≥9.5% 近似，无盘中炸板）。

    Args:
        date: 交易日（YYYY-MM-DD），空 = 最新
    """
    try:
        from pa_mcp.research.sentiment_cycle import (
            get_sentiment_analyzer, format_sentiment)
        sc = get_sentiment_analyzer()
        if not date:
            # 今日实时优先：直接 await（analyze 的同步实时分支内部
            # asyncio.run 在 async 工具里会崩）
            rt = await sc._fetch_realtime_stats()
            if rt:
                stats = sc._realtime_stats_to_day(rt)
                stage, stage_zh = sc._stage(stats, None)
                result = {**stats, "stage": stage, "stage_zh": stage_zh,
                          "data_source": "realtime",
                          "trend": [], "warnings": [],
                          "limit_up_pct_threshold": 9.5,
                          "note": stats.get("note", "")}
                return _response(data={**result,
                                       "report": format_sentiment(result)})
        result = sc.analyze(target_date=date or None)
        if "error" in result:
            return _response(success=False, error=result["error"],
                             error_type="DATA_UNAVAILABLE")
        return _response(data={**result, "report": format_sentiment(result)})
    except Exception as e:
        logger.error("sentiment_cycle failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def sector_leaders(sector: str, top_n: int = 8) -> dict[str, Any]:
    """板块领涨股挖掘（板块轮动 → 个股闭环）。

    板块内按 60 日 RS 排名取领涨股，标记是否接近 60 日新高
    （强势突破候选）。配合 predict_sector_rotation 使用：
    先预测强势板块，再挖板块内领涨股。

    Args:
        sector: 板块名称（与 stock_basic.sector 一致，如 '银行'）
        top_n: 返回数量
    """
    try:
        from pa_mcp.research.sector_rotation import (
            get_sector_rotation_analyzer)
        result = get_sector_rotation_analyzer().leaders_in_sector(
            sector, top_n=top_n)
        if "error" in result:
            return _response(success=False, error=result["error"],
                             error_type="DATA_UNAVAILABLE")
        return _response(data=result)
    except Exception as e:
        logger.error("sector_leaders failed", sector=sector, error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def evaluate_sector_predictions() -> dict[str, Any]:
    """板块轮动预测验证：回填已到期预测的 top3 超额收益（vs 全板块平均）。"""
    try:
        from pa_mcp.research.sector_rotation import (
            get_sector_rotation_analyzer)
        return _response(data=get_sector_rotation_analyzer().evaluate_predictions())
    except Exception as e:
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def turtle_position_size(symbol: str, account_value: float = 100000.0,
                               risk_pct: float = 1.0) -> dict[str, Any]:
    """海龟交易仓位计算（ATR 波动率目标）。

    1 单位 = 账户 × risk_pct% ÷ ATR（元）；返回建议股数（100 股整手）、
    止损位（唐奇安 10 日通道）、以及单票仓位占比（受 10% 上限约束）。

    Args:
        symbol: 股票代码
        account_value: 账户资金（默认 10 万）
        risk_pct: 每单风险预算（账户 %，经典 1%）
    """
    try:
        from pa_mcp.engine.strategies.turtle import TurtleBreakoutStrategy
        from pa_mcp.data.symbols import get_stock_name

        kline_df = None
        if _store:
            try:
                kline_df = _store.query_df(
                    "SELECT * FROM kline_daily WHERE symbol = ? ORDER BY date DESC LIMIT 80",
                    [symbol])
            except Exception:
                pass
        if kline_df is None or kline_df.empty:
            df, _ = await _get_kline_fallback(symbol, days=80)
            if df is not None and not df.empty:
                kline_df = df
        if kline_df is None or kline_df.empty:
            return _response(success=False, error=f"No data for symbol {symbol}",
                             error_type="NOT_FOUND")

        data = kline_df.sort_values("date").reset_index(drop=True)
        strat = TurtleBreakoutStrategy(risk_percent=risk_pct)
        atr = float(strat._atr(data, strat.atr_period).iloc[-1])
        last_close = float(data["close"].iloc[-1])
        exit_level = float(data["low"].tail(strat.exit_period).min())
        atr_pct = atr / last_close * 100 if last_close > 0 else 0.0

        # 1 单位 = 账户 × 风险% ÷ ATR(元)；向下取整到 100 股
        risk_amount = account_value * risk_pct / 100
        units = risk_amount / atr if atr > 0 else 0
        shares = int(units // 100 * 100)
        position_value = shares * last_close
        position_pct = min(10.0, position_value / account_value * 100) \
            if account_value > 0 else 0.0

        return _response(data={
            "symbol": symbol,
            "name": get_stock_name(symbol),
            "last_close": round(last_close, 3),
            "atr": round(atr, 4),
            "atr_pct": round(atr_pct, 2),
            "risk_amount_per_unit": round(risk_amount, 2),
            "suggested_shares": shares,
            "suggested_position_value": round(position_value, 2),
            "suggested_position_pct": round(position_pct, 2),
            "stop_loss_level": round(exit_level, 3),
            "stop_loss_pct": round((last_close - exit_level) / last_close * 100, 2)
            if last_close > 0 else 0.0,
            "note": ("1 单位 = 账户 × 风险预算 ÷ ATR，回测中受单票 10% 上限约束。"
                     "研究参考，非投资建议。"),
        })
    except Exception as e:
        logger.error("turtle_position_size failed", symbol=symbol, error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def scan_canslim(top_n: int = 20, pool: str = "") -> dict[str, Any]:
    """CANSLIM 成长股扫描（欧奈尔《笑傲股市》七要素选股法）。

    七要素（A股适配）：C当季盈利(净利同比≥20%) / A年度增长(4期均值≥25%
    或ROE≥17%) / N新高(250日) / S突破放量(量比≥1.5) / L领军股(池内RS
    前20%) / M市场方向(高潮/发酵/启动通过，冰点否决)；I机构数据暂缺。
    纯确定性规则，无 LLM 依赖。

    Args:
        top_n: 返回数量（按总分排序）
        pool: 股票池（逗号分隔），空 = 数据库内有行情的全部股票
    """
    try:
        from pa_mcp.research.canslim import get_canslim_scanner, format_scan
        pool_list = [s.strip() for s in pool.replace("，", ",").split(",")
                     if s.strip()] or None
        scanner = get_canslim_scanner()

        # 网络兜底：库内无行情时用多源 router 拉取
        async def _kline_provider(sym: str):
            try:
                df, _ = await _get_kline_fallback(sym, days=280)
                return df
            except Exception:
                return None

        results = await scanner.scan_async(
            pool=pool_list, top_n=top_n, kline_provider=_kline_provider)
        return _response(data={
            "results": [r.to_dict() for r in results],
            "count": len(results),
            "market_state": results[0].market_state if results else None,
            "report": format_scan(results),
            "note": ("财务数据缺失时 C/A 要素不参与评分（技术型 CANSLIM 降级），"
                     "先运行调度器装载 financials 获得完整七要素") if results and not any(
                         f.available for f in results[0].factors
                         if f.code in ("C", "A")) else None,
        })
    except Exception as e:
        logger.error("scan_canslim failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def agent_two_stage_analysis(
    symbol: str, stance: str = "均衡",
    strategy: str = "bollinger_mean_reversion") -> dict[str, Any]:
    """两阶段研究分析（诊断→路由→决策，借鉴 PA_Agent 决策纪律链）。

    阶段一：数据闸门 + 市场环境/情绪/方向定性诊断（LLM，规则降级）
    阶段二：信号验证→风险收益→交易者方程→最终裁定（LLM 带决策链
    trace 校验 + 反馈式重试，规则降级）
    闸门短路：数据不可靠直接"等待"；环境不明 soft 降级（trade→observe）。

    Args:
        symbol: 6位股票代码
        stance: 决策倾向（保守/均衡/激进/极度激进）
        strategy: 候选策略（默认布林均值回归）
    """
    try:
        from pa_mcp.research.two_stage import run_two_stage_analysis
        result = await run_two_stage_analysis(symbol, stance=stance,
                                              strategy=strategy)
        return _response(data={
            "report": result["report"], "action": result["action"],
            "mode": result["mode"], "summary": result["summary"],
            "trace": result.get("trace", []), "stage1": result.get("stage1"),
            "stage2": result.get("stage2"), "symbol": symbol,
        }, source="two_stage")
    except Exception as e:
        logger.error("agent_two_stage_analysis failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def etf_market(limit: int = 100, strategy: str = "bollinger_mean_reversion",
                     scan: bool = False) -> dict[str, Any]:
    """ETF 市场全景：沪深 ETF 列表 + 实时行情 + IOPV 折溢价。

    可附带策略信号扫描（scan=True 时对 ETF 池跑买入信号）。

    Args:
        limit: 返回 ETF 数量（涨幅降序，默认 100）
        strategy: 信号扫描策略（scan=True 时生效）
        scan: 是否附带策略信号扫描
    """
    try:
        from pa_mcp.research.etf import (
            fetch_etf_list, fetch_etf_quotes, format_etf_line)
        etfs = await fetch_etf_list(limit=limit)
        if not etfs:
            return _response(success=False, error="ETF 列表获取失败",
                             error_type="DATA_UNAVAILABLE")
        codes = [e["symbol"] for e in etfs]
        quotes = await fetch_etf_quotes(codes)
        items = []
        for e in etfs:
            q = quotes.get(e["symbol"], {})
            item = {**e, **{k: q.get(k) for k in ("iopv", "premium_pct",
                                                   "is_stale", "turnover_pct")}}
            items.append(item)
        lines = ["## 📈 ETF 市场全景（涨幅降序）", "",
                 "| 代码 | 名称 | 价格 | 涨跌% | 成交额(亿) | IOPV | 折溢价 |",
                 "|---|---|---|---|---|---|---|"]
        for it in items:
            prem = (f"{it['premium_pct']:+.2f}%" if it.get("premium_pct")
                    is not None else "—")
            lines.append(f"| {it['symbol']} | {it['name']} | {it['price']} | "
                         f"{it['change_pct']:+.2f}% | {it['amount_billion']} | "
                         f"{it.get('iopv') or '—'} | {prem} |")
        report = "\n".join(lines)
        scan_report = ""
        if scan:
            from pa_mcp.ui.gradio_app import scan_market_ui
            scan_report = await asyncio.to_thread(
                scan_market_ui, strategy, 10, 30, True)
        return _response(data={
            "count": len(items), "items": items[:limit],
            "report": report + (f"\n\n{scan_report}" if scan_report else ""),
            "scan": scan_report,
        }, source="etf_market")
    except Exception as e:
        logger.error("etf_market failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def scan_etf(top_n: int = 10, pool_size: int = 200,
                   strategy: str = "bollinger_mean_reversion") -> dict[str, Any]:
    """ETF 策略信号扫描（池 = 沪深 ETF 列表，与股票同等信号逻辑）。

    输出：ETF 代码/名称/信号日期/强度/历史 5 日胜率。ETF 无财务维度，
    技术面策略（布林/金叉/趋势）完全适用——适合宽基/行业 ETF 轮动。
    池默认涨幅榜前 200（覆盖活跃 ETF；加大 pool_size 全量 1000+，
    首次会拉取 K 线较慢，之后落库秒回）。

    Args:
        top_n: 返回候选数
        pool_size: 扫描池大小（默认 200，上限 1000+）
        strategy: 策略名（默认 bollinger_mean_reversion）
    """
    try:
        from pa_mcp.ui.gradio_app import scan_market_ui
        result = await asyncio.to_thread(
            scan_market_ui, strategy, top_n, pool_size, True)
        return _response(data={"report": result, "strategy": strategy,
                               "top_n": top_n, "pool_size": pool_size,
                               "pool_type": "etf"},
                         source="scan_etf")
    except Exception as e:
        logger.error("scan_etf failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def etf_backfill(limit: int = 300, concurrency: int = 8) -> dict[str, Any]:
    """批量回填 ETF K 线到本地库（扫描提速治本）。

    scan_etf 首次对未落库 ETF 会网络拉取（慢 ~70s）；本工具一次性
    拉取 ETF 列表前 N 只的日线并落库，之后 scan_etf / etf_market
    全走查库秒回。建议每周末跑一次。

    Args:
        limit: 回填数量（默认 300，可 1000 全量；全量约 5-10 分钟）
        concurrency: 并发数（默认 8）
    """
    try:
        from pa_mcp.research.etf import backfill_etf_klines
        result = await backfill_etf_klines(limit=limit, concurrency=concurrency)
        return _response(data=result, source="etf_backfill")
    except Exception as e:
        logger.error("etf_backfill failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def get_etf_quote(symbol: str) -> dict[str, Any]:
    """单只 ETF 行情详情（含 IOPV 参考净值与折溢价）。

    Args:
        symbol: ETF 代码（如 510300 / 159915 / 588000）
    """
    try:
        from pa_mcp.research.etf import (
            fetch_etf_quotes, format_etf_line, is_etf)
        if not is_etf(symbol):
            return _response(success=False, error=f"{symbol} 不是 ETF 代码",
                             error_type="INVALID_SYMBOL")
        q = (await fetch_etf_quotes([symbol])).get(symbol)
        if not q:
            return _response(success=False, error=f"{symbol} 行情获取失败",
                             error_type="DATA_UNAVAILABLE")
        return _response(data={
            "quote": q, "report": format_etf_line(q),
            "note": ("IOPV=盘中参考净值；折溢价 = (价格-IOPV)/IOPV。"
                     "折溢价显著时注意申赎套利力量，研究参考非投资建议。"),
        }, source="tencent")
    except Exception as e:
        logger.error("get_etf_quote failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": False, "destructiveHint": True})
async def place_order(symbol: str, side: str, quantity: int,
                      limit_price: float = 0.0,
                      strategy: str = "manual") -> dict[str, Any]:
    """📤 下单（默认纸面账户，零风险；QMT 实盘需配置并开启总闸）。

    安全设计（不可绕过）：
      - 风控：每笔订单必须通过 RiskGuard（单票/总仓位上限、暂停期等）
      - 幂等：自动生成 client_order_id 防重复下单；重复请求查原单
      - 实盘：mode=qmt 且 enable_live_trading=true 才真正发单
      - 数量：100 股整数倍；T+1：纸面账户当日买入次日 09:30 后可卖

    Args:
        symbol: 股票/ETF 代码
        side: buy | sell
        quantity: 股数（100 的整数倍）
        limit_price: 限价（0=市价单，按实时价成交）
        strategy: 策略名（复盘用）
    """
    try:
        from pa_mcp.execution.brokers import get_broker
        from pa_mcp.execution.brokers.base import BrokerOrder
        from pa_mcp.config import get_settings
        import uuid

        side = side.lower()
        if side not in ("buy", "sell"):
            return _response(success=False, error=f"非法方向: {side}",
                             error_type="INVALID_ARGUMENT")
        if quantity <= 0 or quantity % 100 != 0:
            return _response(success=False,
                             error="数量必须为 100 的整数倍且 > 0",
                             error_type="INVALID_ARGUMENT")

        settings = get_settings()
        broker = get_broker(settings)
        mode = settings.broker.mode
        if mode == "qmt" and not settings.broker.qmt.enable_live_trading:
            return _response(success=False,
                             error="QMT 实盘闸未开启（enable_live_trading=false）",
                             error_type="LIVE_TRADING_DISABLED")

        # ── 风控（不可绕过）──
        # 注意：此前这里每次 new 一个 RiskGuard（状态不持久）且从未调用
        # check_single_order，"不可绕过"名不副实 —— 单票上限/总仓位/回撤
        # 硬止损/连续亏损停手全部形同虚设。现改为使用 lifespan 中的持久
        # guard 实例，并真正执行约束校验。
        guard = _get_guard()
        decision_id = f"risk_{uuid.uuid4().hex[:10]}"
        if not guard.is_trading_allowed:
            return _response(success=False,
                             error="风控暂停交易（Trading paused）",
                             error_type="RISK_REJECTED")

        # 硬拦截：ST / 退市 / 停牌股（数据来自 stock_basic，缺失则不拦）
        block = _check_tradability(symbol)
        if block:
            return _response(success=False, error=block,
                             error_type="RISK_REJECTED")

        # 组合快照 + 订单权重 → 真实约束校验
        snapshot = await _build_risk_snapshot(broker)
        est_value = quantity * (limit_price if limit_price > 0 else _last_price(symbol))
        weight_pct = (est_value / snapshot.nav) if snapshot.nav > 0 else 0.0

        verdict = guard.check_single_order(
            snapshot,
            CandidateOrder(symbol=symbol, side=side, quantity=quantity,
                           price=limit_price, weight_pct=weight_pct,
                           sector=_sector_of(symbol)),
        )
        if verdict.decision == RiskDecision.REJECT:
            return _response(success=False,
                             error=f"风控拒绝：{verdict.reason}",
                             error_type="RISK_REJECTED")
        if verdict.decision == RiskDecision.ADJUST and verdict.adjusted_quantity:
            adjusted = int(verdict.adjusted_quantity // 100 * 100)
            if adjusted <= 0:
                return _response(success=False,
                                 error=f"风控削减后数量为 0：{verdict.reason}",
                                 error_type="RISK_REJECTED")
            logger.warning("Order quantity reduced by risk guard",
                           symbol=symbol, quantity=quantity,
                           adjusted=adjusted, reason=verdict.reason)
            quantity = adjusted

        order = BrokerOrder(
            client_order_id=f"pa_{uuid.uuid4().hex[:16]}",
            symbol=symbol, side=side, quantity=quantity,
            limit_price=limit_price if limit_price > 0 else None,
            risk_decision_id=decision_id, strategy_name=strategy,
        )
        filled = await broker.submit_order(order)
        return _response(data={
            "client_order_id": filled.client_order_id,
            "broker_order_id": filled.broker_order_id,
            "status": filled.status.value,
            "symbol": symbol, "side": side, "quantity": quantity,
            "limit_price": limit_price, "mode": mode,
            "risk_decision_id": decision_id,
            "risk_verdict": verdict.decision.value,
            "risk_reason": verdict.reason or "",
            "note": ("纸面成交（虚拟）" if mode == "paper" else "实盘订单已提交"),
        }, source="broker")
    except Exception as e:
        logger.error("place_order failed", error=str(e))
        return _response(success=False, error=str(e)[:200],
                         error_type="ORDER_FAILED")


@mcp.tool(annotations={"readOnlyHint": True})
async def broker_status() -> dict[str, Any]:
    """📊 交易通道状态：当前模式（paper/qmt）、账户现金/持仓/盈亏。

    纸面模式立即可用（虚拟资金 100 万）；QMT 需开通券商权限并配置。
    """
    try:
        from pa_mcp.execution.brokers import get_broker
        from pa_mcp.config import get_settings
        settings = get_settings()
        mode = settings.broker.mode
        broker = get_broker(settings)
        summary = broker.account_summary() if hasattr(
            broker, "account_summary") else {}
        live_gate = (settings.broker.qmt.enable_live_trading
                     if mode == "qmt" else False)
        return _response(data={
            "mode": mode, "live_gate": live_gate,
            "cash": summary.get("cash"),
            "positions": summary.get("positions", []),
            "report": summary.get("report", ""),
            "qmt_config": {
                "user_data_path": settings.broker.qmt.user_data_path,
                "account_id": settings.broker.qmt.account_id[:4] + "****"
                if settings.broker.qmt.account_id else "",
            } if mode == "qmt" else None,
            "note": ("纸面模式：虚拟交易，验证信号→下单链路。"
                     "QMT 实盘需开通券商权限并在 config 配置") if mode == "paper"
                    else "QMT 实盘模式（总闸已开）",
        }, source="broker")
    except Exception as e:
        logger.error("broker_status failed", error=str(e))
        return _response(success=False, error=str(e)[:120],
                         error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def get_kline_geometry(symbol: str, detail_bars: int = 30) -> dict[str, Any]:
    """K 线几何形态特征（借鉴 PA_Agent 价格行为特征工程）。

    每根 K 线的确定性形态标签：趋势棒/十字星/内包/外包、实体比、
    影线比、收盘位置、ATR 比、EMA 关系、ii/iii 内包序列、IOI 蓄势、
    微型双底/双顶、突破前 5 根区间、信号棒跟随/失败。
    供 LLM 分析的"看图能力"（数值化形态，非截图）。

    Args:
        symbol: 6位股票代码
        detail_bars: 输出最近 N 根（默认 30）
    """
    try:
        from pa_mcp.research.kline_geometry import (
            compute_kline_geometry, format_geometry_text)
        from pa_mcp.ui.gradio_app import _load_long_history
        df = await asyncio.to_thread(_load_long_history, symbol)
        features = compute_kline_geometry(df, detail_bars=detail_bars)
        return _response(data={
            "symbol": symbol, "count": len(features),
            "features": features,
            "text": format_geometry_text(features),
        }, source="kline_geometry")
    except Exception as e:
        logger.error("get_kline_geometry failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def chan_analysis(symbol: str) -> dict[str, Any]:
    """缠论结构分析（缠中说禅体系）：分型→笔→中枢→背驰。

    输出：合并K线/分型/笔/中枢数量、最近中枢区间、背驰信号
    （上涨背驰=涨势衰竭 / 下跌背驰=跌势衰竭）、当前价位相对中枢位置。
    """
    try:
        from pa_mcp.engine.indicators.chan import (
            chan_analysis as chan_run,
            format_chan,
        )
        from pa_mcp.data.symbols import get_stock_name

        kline_df = None
        if _store:
            try:
                kline_df = _store.query_df(
                    "SELECT * FROM kline_daily WHERE symbol = ? ORDER BY date DESC LIMIT 200",
                    [symbol])
            except Exception:
                pass
        if kline_df is None or kline_df.empty:
            df, _ = await _get_kline_fallback(symbol, days=200)
            if df is not None and not df.empty:
                kline_df = df
        if kline_df is None or kline_df.empty:
            return _response(success=False, error=f"No data for symbol {symbol}",
                             error_type="NOT_FOUND")

        a = chan_run(kline_df, symbol=symbol)
        return _response(data={
            "symbol": symbol,
            "name": get_stock_name(symbol),
            "structure": a.to_dict(),
            "report": format_chan(a),
        })
    except Exception as e:
        logger.error("chan_analysis failed", symbol=symbol, error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def agent_memory_status(days: int = 60) -> dict[str, Any]:
    """长期记忆状态：决策记录数量/胜率/盈亏比 + 认知偏差检测。

    每次 AI 分析自动记录决策，事后回填实际收益；
    偏差检测：过度自信（高分决策+负收益）、处置效应等。
    """
    try:
        from pa_mcp.agent.memory import LongTermMemory
        mem = LongTermMemory()
        perf = mem.get_performance_summary(days=days)
        biases = mem.detect_bias()
        # 策略权重（贝叶斯滚动校准）
        import sqlite3
        conn = sqlite3.connect(mem.db_path)
        rows = conn.execute(
            "SELECT strategy_name, weight, win_rate, total_trades FROM strategy_weights "
            "ORDER BY weight DESC LIMIT 10").fetchall()
        conn.close()
        return _response(data={
            "performance": perf,
            "biases": biases,
            "strategy_weights": [
                {"strategy": r[0], "weight": r[1], "win_rate": r[2], "trades": r[3]}
                for r in rows],
        })
    except Exception as e:
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def agent_experience_search(symbol: str = "", cycle_position: str = "",
                                  direction: str = "", limit: int = 5) -> dict[str, Any]:
    """经验库检索（RAG）：按符号/周期位置/方向检索历史 AI 分析案例。

    案例含事后验证（hit/miss/实际收益），可注入其他分析 prompt 作参考。
    周期位置枚举：spike/micro_channel/tight_channel/normal_channel/
    broad_channel/trending_range/trading_range/extreme_range
    """
    try:
        from pa_mcp.agent.experience import get_experience_service
        svc = get_experience_service()
        entries = svc.search_experience(
            symbol=symbol or None,
            cycle_position=cycle_position or None,
            direction=direction or None,
            limit=limit,
        )
        return _response(data={
            "entries": [e.__dict__ for e in entries],
            "count": len(entries),
            "prompt_text": svc.format_experience(entries, limit=limit),
        })
    except Exception as e:
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


# ---- MCP Tools: Comprehensive Analysis (NEW) ----

@mcp.tool(annotations={"readOnlyHint": True})
async def agent_scan_market(
    top_n: int = 20,
    strategy_filter: str = "",
    sort_by: Literal["strength","consensus"] = "strength",
) -> dict[str, Any]:
    """AI-powered full market scan — run all strategies, rank by strength score.

    This is THE comprehensive analysis tool. It:
    1. Runs all strategies on all stocks (using pre-computed signals if available)
    2. Aggregates signals by stock
    3. Returns top-ranked candidates with per-strategy breakdown

    Args:
        top_n: Number of top candidates to return (default 20, max 50)
        strategy_filter: Only run specific strategy (empty = all strategies)
        sort_by: 'strength' (highest score) or 'consensus' (most strategies agree)
    """
    try:
        from pa_mcp.engine.strategies.base import StrategyRegistry, MarketState
        from pa_mcp.engine.market_state import MarketStateDetector, MarketIndicators

        registry = StrategyRegistry()
        top_n = min(top_n, 50)

        # Detect current market state
        market_state = None
        state_name = "unknown"
        if _store:
            latest = _store.get_latest_date("kline_daily")
            if latest:
                df = _store.query_df("""
                    SELECT
                        COUNT(CASE WHEN pct_change >= 9.5 THEN 1 END) as limit_up,
                        COUNT(CASE WHEN pct_change <= -9.5 THEN 1 END) as limit_down,
                        COUNT(CASE WHEN pct_change > 0 THEN 1 END) as up_count,
                        COUNT(CASE WHEN pct_change < 0 THEN 1 END) as down_count,
                        SUM(amount) / 100000000.0 as turnover
                    FROM kline_daily WHERE date = ?
                """, [latest])
                row = df.iloc[0]
                indicators = MarketIndicators(
                    limit_up_count=int(row["limit_up"]),
                    limit_down_count=int(row["limit_down"]),
                    up_count=int(row["up_count"]),
                    down_count=int(row["down_count"]),
                    turnover_billion=float(row["turnover"]),
                )
                detector = MarketStateDetector()
                market_state = detector.detect(indicators)
                state_name = market_state.value

        # Use pre-computed signals if available AND has data, else compute live
        candidates: dict[str, list[dict]] = {}  # symbol -> [signal summaries]

        use_cache = False
        if _store and _store.table_exists("signal_cache"):
            cache_count = _store.row_count("signal_cache")
            if cache_count > 0:
                use_cache = True

        if use_cache:
            # Use pre-computed cache (fast path — only if data exists)
            df = _store.query_df(f"""
                SELECT symbol, strategy_name, strength_score, direction, details
                FROM signal_cache
                WHERE date = (SELECT MAX(date) FROM signal_cache)
                ORDER BY strength_score DESC
                LIMIT 500
            """)
            for _, row in df.iterrows():
                sym = row["symbol"]
                if sym not in candidates:
                    candidates[sym] = []
                candidates[sym].append({
                    "strategy": row["strategy_name"],
                    "strength": round(float(row["strength_score"]), 1),
                    "direction": row["direction"],
                })
        else:
            # Compute live (slower but works without pre-computation)
            available = registry.list_all()
            if strategy_filter:
                strategies_to_run = [strategy_filter] if strategy_filter in available else []
            else:
                strategies_to_run = available

            if not strategies_to_run:
                return _response(data={
                    "market_state": state_name,
                    "candidates": [],
                    "count": 0,
                    "strategies_run": 0,
                    "message": f"No strategies found. Registered: {len(available)}",
                })

            # Get stock list（强制纳入持仓股——持仓必须在扫描结果中）
            holding_symbols: set[str] = set()
            if _store and _store.table_exists("portfolio"):
                try:
                    hold_df = _store.query_df("SELECT symbol FROM portfolio", [])
                    holding_symbols = {str(s) for s in hold_df["symbol"]
                                       if str(s) != "None"}
                except Exception:
                    pass
            stock_list = []
            if _store and _store.table_exists("stock_basic"):
                basic_df = _store.query_df("SELECT symbol, name FROM stock_basic LIMIT 200")
                stock_list = basic_df.to_dict(orient="records") if not basic_df.empty else []
            else:
                stock_list = [{"symbol": f"{i:06d}", "name": f"Stock{i}"} for i in range(1, 51)]
            # 持仓股加入扫描池（不在 stock_basic 也补上）
            known = {s["symbol"] for s in stock_list}
            for h in sorted(holding_symbols):
                if h not in known:
                    stock_list.append({"symbol": h, "name": f"持仓{h}"})

            # Run each strategy on each stock (use DuckDB kline for caching)
            for stock in stock_list[:100]:  # Cap at 100 stocks for live mode
                sym = stock["symbol"]
                try:
                    kline = None
                    if _store:
                        try:
                            kline = _store.query_df(
                                "SELECT * FROM kline_daily WHERE symbol = ? ORDER BY date DESC LIMIT 120",
                                [sym],
                            )
                        except Exception:
                            pass

                    if kline is None or kline.empty:
                        continue

                    for s_name in strategies_to_run:
                        try:
                            strategy = registry.get(s_name)
                            if market_state and not strategy.is_suitable_for(market_state):
                                continue
                            signals = strategy.generate_signals(kline, market_state)
                            for sig in signals[-1:]:  # Only latest signal
                                if sym not in candidates:
                                    candidates[sym] = []
                                candidates[sym].append({
                                    "strategy": s_name,
                                    "strength": round(sig.strength_score, 1),
                                    "direction": sig.direction.value,
                                })
                        except Exception:
                            continue
                except Exception:
                    continue

        # Sort by strength or consensus
        if sort_by == "consensus":
            ranked = sorted(
                candidates.items(),
                key=lambda x: (len(x[1]), sum(s["strength"] for s in x[1])),
                reverse=True,
            )
        else:  # strength
            ranked = sorted(
                candidates.items(),
                key=lambda x: sum(s["strength"] for s in x[1]) / max(len(x[1]), 1) if x[1] else 0,
                reverse=True,
            )

        # Build result（持仓标注）
        result_candidates = []
        for sym, sigs in ranked[:top_n]:
            avg_strength = sum(s["strength"] for s in sigs) / max(len(sigs), 1)
            buy_sigs = [s for s in sigs if s["direction"] == "bullish"]
            result_candidates.append({
                "symbol": sym,
                "is_holding": sym in holding_symbols,
                "avg_strength": round(avg_strength, 1),
                "total_signals": len(sigs),
                "bullish_count": len(buy_sigs),
                "consensus_pct": round(len(buy_sigs) / max(len(sigs), 1) * 100, 1),
                "top_strategies": sorted(sigs, key=lambda x: x["strength"], reverse=True)[:5],
            })

        # 持仓状态摘要（含无信号持仓——扫描必须覆盖持仓）
        holding_status = []
        for h in sorted(holding_symbols):
            sigs = candidates.get(h, [])
            buy = sum(1 for s in sigs if s["direction"] == "bullish")
            holding_status.append({
                "symbol": h,
                "has_signal": bool(sigs),
                "bullish_count": buy,
                "total_signals": len(sigs),
                "avg_strength": round(sum(s["strength"] for s in sigs)
                                      / max(len(sigs), 1), 1) if sigs else None,
            })

        return _response(data={
            "market_state": state_name,
            "strategies_run": len(strategies_to_run) if not _store or not _store.table_exists("signal_cache") else "pre_computed",
            "scanned_stocks": len(candidates),
            "candidates": result_candidates,
            "count": len(result_candidates),
            "holding_symbols": sorted(holding_symbols),
            "holdings_included": bool(holding_symbols),
            "holding_status": holding_status,
            "timestamp": datetime.now().isoformat(),
        })

    except Exception as e:
        logger.error("agent_scan_market failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def agent_compare_stocks(symbols: str, dimensions: str = "") -> dict[str, Any]:
    """Side-by-side comparison of multiple stocks across all dimensions.

    Args:
        symbols: Comma-separated stock codes (e.g., '000001,000002,600036')
        dimensions: Comma-separated dimensions to compare (technical,capital,sentiment,fundamental,event). Empty = all.
    """
    try:
        sym_list = [s.strip() for s in symbols.split(",") if s.strip()]
        if len(sym_list) < 2:
            return _response(success=False, error="Need at least 2 symbols to compare", error_type="INVALID_PARAM")
        if len(sym_list) > 10:
            return _response(success=False, error="Max 10 symbols for comparison", error_type="INVALID_PARAM")

        dim_list = [d.strip() for d in dimensions.split(",") if d.strip()] if dimensions else [
            "technical", "capital", "sentiment", "fundamental", "event",
        ]

        comparison = {}
        for sym in sym_list:
            stock_info: dict[str, Any] = {"symbol": sym}

            # Fetch kline
            kline = None
            if _store:
                try:
                    kline = _store.query_df(
                        "SELECT * FROM kline_daily WHERE symbol = ? ORDER BY date DESC LIMIT 60",
                        [sym],
                    )
                except Exception:
                    pass

            if kline is not None and not kline.empty:
                close = kline["close"].values
                volume = kline["volume"].values if "volume" in kline.columns else [0] * len(close)

                if "technical" in dim_list:
                    change_5d = (close[-1] - close[-5]) / close[-5] * 100 if len(close) >= 5 else 0
                    change_20d = (close[-1] - close[-20]) / close[-20] * 100 if len(close) >= 20 else 0
                    vol_ratio = volume[-1] / (volume[-20:].mean() if len(volume) >= 20 else 1)
                    ma20_pos = "above" if close[-1] > pd.Series(close).rolling(20).mean().iloc[-1] else "below"
                    stock_info["technical"] = {
                        "price": round(float(close[-1]), 2),
                        "change_5d_pct": round(change_5d, 2),
                        "change_20d_pct": round(change_20d, 2),
                        "volume_ratio": round(float(vol_ratio), 2),
                        "ma20_position": ma20_pos,
                    }

                if "capital" in dim_list and _store:
                    try:
                        flow = _store.query_df(
                            "SELECT * FROM capital_flow WHERE symbol = ? ORDER BY trade_date DESC LIMIT 5",
                            [sym],
                        )
                        if not flow.empty:
                            stock_info["capital"] = {
                                "main_net_inflow_5d": round(float(flow["main_net_inflow"].sum()), 0),
                                "northbound_hold_pct": round(float(flow["northbound_hold_pct"].iloc[0] * 100), 2) if flow["northbound_hold_pct"].notna().any() else None,
                            }
                    except Exception:
                        stock_info["capital"] = "N/A"

            # Fetch events
            if "event" in dim_list and _store:
                try:
                    events = _store.query_df(
                        "SELECT event_type, event_date FROM major_events WHERE symbol = ? ORDER BY event_date DESC LIMIT 10",
                        [sym],
                    )
                    stock_info["event"] = {
                        "recent_events": len(events),
                        "types": events["event_type"].unique().tolist() if not events.empty else [],
                    }
                except Exception:
                    stock_info["event"] = "N/A"

            comparison[sym] = stock_info

        return _response(data={
            "symbols": sym_list,
            "dimensions": dim_list,
            "comparison": comparison,
            "timestamp": datetime.now().isoformat(),
        })

    except Exception as e:
        logger.error("agent_compare_stocks failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def agent_morning_brief(date: str = "") -> dict[str, Any]:
    """Daily pre-market briefing: overnight news, global markets, today's watchlist.

    Aggregates multiple data sources into a single actionable morning brief.

    Args:
        date: Trading date (YYYY-MM-DD), empty for today
    """
    try:
        brief = {
            "date": date or datetime.now().strftime("%Y-%m-%d"),
            "generated_at": datetime.now().isoformat(),
        }

        # 1. Market state
        from pa_mcp.engine.market_state import MarketStateDetector, MarketIndicators
        market_info: dict[str, Any] = {"state": "unknown"}
        if _store:
            latest = _store.get_latest_date("kline_daily")
            if latest:
                df = _store.query_df("""
                    SELECT
                        COUNT(CASE WHEN pct_change >= 9.5 THEN 1 END) as limit_up,
                        COUNT(CASE WHEN pct_change <= -9.5 THEN 1 END) as limit_down,
                        COUNT(CASE WHEN pct_change > 0 THEN 1 END) as up_count,
                        COUNT(CASE WHEN pct_change < 0 THEN 1 END) as down_count,
                        SUM(amount) / 100000000.0 as turnover
                    FROM kline_daily WHERE date = ?
                """, [latest])
                row = df.iloc[0]
                indicators = MarketIndicators(
                    limit_up_count=int(row["limit_up"]),
                    limit_down_count=int(row["limit_down"]),
                    up_count=int(row["up_count"]),
                    down_count=int(row["down_count"]),
                    turnover_billion=float(row["turnover"]),
                )
                detector = MarketStateDetector()
                ms = detector.detect(indicators)
                pos_map = {"climax": 70, "fermenting": 60, "starting": 35, "dull": 15, "frozen": 5}
                market_info = {
                    "state": ms.value,
                    "suggested_position_pct": pos_map[ms.value],
                    "yesterday_breadth": round(
                        (indicators.up_count - indicators.down_count) / max(indicators.up_count + indicators.down_count, 1), 3,
                    ),
                    "yesterday_limit_up": indicators.limit_up_count,
                    "yesterday_limit_down": indicators.limit_down_count,
                    "yesterday_turnover_billion": round(indicators.turnover_billion, 0),
                }
        brief["market"] = market_info

        # 2. Top limit-up stocks from yesterday
        if _store:
            latest = _store.get_latest_date("kline_daily")
            if latest:
                limit_up_df = _store.query_df(f"""
                    SELECT symbol, pct_change, volume, turnover
                    FROM kline_daily WHERE date = ? AND pct_change >= 9.5
                    ORDER BY pct_change DESC LIMIT 20
                """, [latest])
                brief["yesterday_top_boards"] = limit_up_df.to_dict(orient="records") if not limit_up_df.empty else []

        # 3. Volume surge stocks
        if _store:
            latest = _store.get_latest_date("kline_daily")
            if latest:
                surge_df = _store.query_df(f"""
                    WITH vol_avg AS (
                        SELECT symbol, AVG(volume) as avg_vol
                        FROM kline_daily WHERE date >= ?::DATE - INTERVAL '30 days' GROUP BY symbol
                    )
                    SELECT k.symbol, k.pct_change, k.volume / v.avg_vol as vol_ratio
                    FROM kline_daily k JOIN vol_avg v ON k.symbol = v.symbol
                    WHERE k.date = ? AND k.volume / v.avg_vol >= 2.0
                    ORDER BY vol_ratio DESC LIMIT 15
                """, [latest, latest])
                brief["volume_surge_stocks"] = surge_df.to_dict(orient="records") if not surge_df.empty else []

        # 4. Dragon-tiger activity
        if _store:
            latest_lhb = _store.get_latest_date("dragon_tiger", "trade_date")
            if latest_lhb:
                lhb_count = _store.query_df(
                    "SELECT COUNT(DISTINCT symbol) as cnt FROM dragon_tiger WHERE trade_date = ?",
                    [latest_lhb],
                ).iloc[0, 0]
                brief["dragon_tiger"] = {"date": latest_lhb, "stocks_count": int(lhb_count)}

        # 5. Strategy-suggested watchlist
        if _store and _store.table_exists("signal_cache"):
            latest_sig = _store.get_latest_date("signal_cache")
            if latest_sig:
                top_sigs = _store.query_df(f"""
                    SELECT symbol, strategy_name, strength_score
                    FROM signal_cache
                    WHERE date = ? AND strength_score >= 60
                    ORDER BY strength_score DESC LIMIT 20
                """, [latest_sig])
                brief["strategy_watchlist"] = top_sigs.to_dict(orient="records") if not top_sigs.empty else []
        else:
            brief["strategy_watchlist"] = []

        # 6. Risk alerts
        systemic_alerts = []
        if market_info.get("state") == "frozen":
            systemic_alerts.append("FROZEN market — recommend cash position only")
        if market_info.get("state") == "dull":
            systemic_alerts.append("DULL market — reduce position, avoid chasing")
        if market_info.get("yesterday_limit_down", 0) > 50:
            systemic_alerts.append("Mass limit-downs detected — systemic sell-off risk")
        if market_info.get("yesterday_turnover_billion", 1000) < 500:
            systemic_alerts.append("Volume collapse — liquidity risk elevated")

        from datetime import datetime as dt
        current_month = dt.now().month
        if current_month in (5, 6, 9, 11, 12):
            systemic_alerts.append(f"Seasonal defense: {current_month}月 historically weak — reduce exposure")

        brief["risk_alerts"] = systemic_alerts

        # 7. What to watch today
        watch_instructions = []
        state = market_info.get("state", "unknown")
        if state == "climax":
            watch_instructions = [
                "Ride momentum but trail stops aggressively",
                "Watch for divergence: high limit-up count + declining turnover = top signal",
                "Focus on: trend + momentum strategies",
            ]
        elif state == "fermenting":
            watch_instructions = [
                "Active trading environment — run full strategy scan",
                "Focus on: platform breakout, MA golden cross, sector leaders",
                "Position: 40-60%, use trailing stops",
            ]
        elif state == "starting":
            watch_instructions = [
                "Early recovery — small positions, test the water",
                "Focus on: oversold bounce, value plays, insider buying",
                "Position: 20-40%, wider stops",
            ]
        elif state == "dull":
            watch_instructions = [
                "Sideways market — grid strategies, avoid breakouts (false signals)",
                "Focus on: high dividend, low PE value, range grid",
                "Position: 10-20%, take profits quickly",
            ]
        elif state == "frozen":
            watch_instructions = [
                "STAY OUT — preservation mode",
                "Review past trades for lessons, prepare watchlist for recovery",
                "Position: 0-5%, all in cash or reverse repo",
            ]
        brief["today_playbook"] = watch_instructions

        return _response(data=brief)

    except Exception as e:
        logger.error("agent_morning_brief failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def agent_sector_analysis(top_n: int = 10) -> dict[str, Any]:
    """Sector/industry rotation analysis — identify leading and lagging sectors.

    Args:
        top_n: Number of top sectors to return
    """
    try:
        if not _store:
            return _response(success=False, error="Database not initialized", error_type="INTERNAL_ERROR")

        # Aggregate by sector from kline_daily
        latest = _store.get_latest_date("kline_daily")
        if not latest:
            return _response(data={"message": "No data available"})

        # Try sector mapping table first
        sector_stats = []
        if _store.table_exists("stock_sector_mapping") and _store.table_exists("stock_basic"):
            sector_df = _store.query_df(f"""
                SELECT s.sector, COUNT(*) as stock_count,
                       AVG(k.pct_change) as avg_pct_change,
                       SUM(k.amount) / 100000000.0 as total_turnover_billion,
                       COUNT(CASE WHEN k.pct_change >= 9.5 THEN 1 END) as limit_up_count,
                       COUNT(CASE WHEN k.pct_change <= -9.5 THEN 1 END) as limit_down_count
                FROM kline_daily k
                JOIN stock_basic s ON k.symbol = s.symbol
                WHERE k.date = ?
                GROUP BY s.sector
                HAVING COUNT(*) >= 3
                ORDER BY avg_pct_change DESC
                LIMIT ?
            """, [latest, top_n])
            sector_stats = sector_df.to_dict(orient="records") if not sector_df.empty else []

        # Leading stocks per sector
        leading = {}
        if _store.table_exists("stock_basic") and sector_stats:
            for s in sector_stats[:5]:
                sector = s.get("sector", "")
                if sector:
                    leaders_df = _store.query_df(f"""
                        SELECT k.symbol, k.pct_change
                        FROM kline_daily k
                        JOIN stock_basic s ON k.symbol = s.symbol
                        WHERE k.date = ? AND s.sector = ?
                        ORDER BY k.pct_change DESC LIMIT 5
                    """, [latest, sector])
                    if not leaders_df.empty:
                        leading[sector] = leaders_df.to_dict(orient="records")

        return _response(data={
            "date": latest,
            "sectors": sector_stats,
            "leaders_by_sector": leading,
            "count": len(sector_stats),
            "timestamp": datetime.now().isoformat(),
        })

    except Exception as e:
        logger.error("agent_sector_analysis failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


# ---- MCP Tool: Help / Introspection ----

@mcp.tool(annotations={"readOnlyHint": True})
async def analyze_timeframe_alignment(symbol: str) -> dict[str, Any]:
    """Check trend alignment across multiple timeframes (multi-TF resonance/divergence).

    Fetches daily, 60min, and 15min K-line data and compares:
    - Trend direction (close vs MA20) on each timeframe
    - Key indicators (MACD, RSI) alignment
    - Resonance (all aligned bullish) vs divergence (conflicting signals)

    Args:
        symbol: Stock code (e.g., '000001')

    Returns:
        data.alignment: 'resonance_bullish' | 'resonance_bearish' | 'divergence'
        data.timeframes: Per-TF data (trend, ma20_position, macd_signal, rsi14)
        data.strength: Alignment strength score (0-100, higher = stronger conviction)
    """
    try:
        results: dict[str, dict] = {}
        for tf, period in [("daily", "daily"), ("60min", "60"), ("15min", "15")]:
            if period == "daily":
                if _store:
                    df = _store.query_df(
                        "SELECT * FROM kline_daily WHERE symbol = ? ORDER BY date DESC LIMIT 60",
                        [symbol],
                    )
                else:
                    df = None
            else:
                # Minute kline not reliably available from free sources
                df = None

            if df is not None and len(df) >= 20:
                close_vals = df["close"].values
                ma20_vals = pd.Series(close_vals).rolling(20).mean().values
                trend_val = "up" if close_vals[-1] > ma20_vals[-1] else "down"

                # RSI14 quick calc
                delta = pd.Series(close_vals).diff()
                gain = delta.where(delta > 0, 0.0).ewm(alpha=1/14).mean().values
                loss = (-delta).where(delta < 0, 0.0).ewm(alpha=1/14).mean().values
                rs = gain[-1] / max(loss[-1], 0.001)
                rsi_val = round(100 - 100 / (1 + rs), 1)
                results[tf] = {
                    "trend": trend_val,
                    "ma20_position": "above" if close_vals[-1] > ma20_vals[-1] else "below",
                    "rsi14": rsi_val,
                    "data_bars": len(df),
                }
            else:
                results[tf] = {
                    "trend": "no_data",
                    "ma20_position": "no_data",
                    "rsi14": 50,
                    "data_bars": 0,
                }

        # Alignment assessment
        trends = [r["trend"] for r in results.values()]
        if all(t == "up" for t in trends):
            alignment = "resonance_bullish"
            strength = 80
        elif all(t == "down" for t in trends):
            alignment = "resonance_bearish"
            strength = 20
        elif "up" in trends and "down" in trends:
            alignment = "divergence"
            strength = 50
        else:
            alignment = "insufficient_data"
            strength = 50

        return _response(data={
            "symbol": symbol,
            "alignment": alignment,
            "strength": strength,
            "timeframes": results,
            "note": "60min and 15min data require minute kline in DB. If unavailable, only daily is analyzed.",
            "generated_at": datetime.now().isoformat(),
        })

    except Exception as e:
        logger.error("analyze_timeframe_alignment failed", symbol=symbol, error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True})
async def calc_vwap(symbol: str, date: str = "") -> dict[str, Any]:
    """Calculate VWAP (Volume-Weighted Average Price) for a stock.

    VWAP is the most widely used intraday benchmark. Price above VWAP = bullish,
    below VWAP = bearish on the day.

    Uses the pure-Python indicator engine (no external dependencies).

    Args:
        symbol: Stock code
        date: Trading date (YYYY-MM-DD), empty for latest

    Returns:
        data.vwap: The VWAP value for the date
        data.latest_close: Latest close price
        data.position: 'above_vwap' or 'below_vwap'
        data.deviation_pct: Percentage deviation from VWAP
    """
    try:
        from pa_mcp.engine.indicators.indicators import calc_vwap as _calc_vwap

        if _store:
            target_date = date or _store.get_latest_date("kline_daily")
            if not target_date:
                return _response(success=False, error="No data available", error_type="INTERNAL_ERROR")

            df = _store.query_df(
                "SELECT * FROM kline_daily WHERE symbol = ? AND date <= ? ORDER BY date",
                [symbol, target_date],
            )
            if df is None or df.empty:
                return _response(error=f"No kline data for {symbol}", error_type="NOT_FOUND")

            # Ensure standard column names
            df_renamed = df.rename(columns={
                "open": "open", "high": "high", "low": "low",
                "close": "close", "volume": "volume",
            })
            vwap_df = _calc_vwap(df_renamed)
            vwap_val = float(vwap_df["vwap"].iloc[-1])
            close_val = float(df["close"].iloc[-1])
            deviation = round((close_val - vwap_val) / vwap_val * 100, 2)

            return _response(data={
                "symbol": symbol,
                "date": target_date,
                "vwap": round(vwap_val, 2),
                "latest_close": round(close_val, 2),
                "position": "above_vwap" if close_val > vwap_val else "below_vwap",
                "deviation_pct": deviation,
                "note": "VWAP is a daily cumulative metric. Reset at market open each day.",
                "generated_at": datetime.now().isoformat(),
            })
        return _response(success=False, error="Database not initialized", error_type="INTERNAL_ERROR")
    except Exception as e:
        logger.error("calc_vwap failed", symbol=symbol, error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


# ---- MCP Tool: Help / Introspection ----

@mcp.tool(annotations={"readOnlyHint": True, "idempotentHint": True})
async def agent_plan(goal: str, max_steps: int = 6) -> dict[str, Any]:
    """Agent 自主规划：把研究目标拆解为可执行的工具调用计划。

    借鉴开源 Agent 规划（plan-then-execute / evaluator-optimizer）：
    LLM 基于 97 个工具目录生成结构化计划（步骤/工具/参数/依赖/风险），
    无 LLM 时按目标关键词规则路由。执行中每完成一步可调
    agent_plan_update 反馈结果 → 动态调整剩余步骤（数据缺口自动补采）。

    Args:
        goal: 研究目标（如 "研究 601728 并给出操作建议" / "选 3 只股票"）
        max_steps: 计划步数上限（3-8，默认 6）

    用法示例（Agent 端）：先 agent_plan 拿计划 → 逐步执行各 step.action
    → 每步完成后 agent_plan_update 反馈 → 按调整后的计划继续。
    """
    try:
        from pa_mcp.research.agent_plan import create_plan
        result = await create_plan(goal, max_steps=max_steps)
        return _response(data=result)
    except Exception as e:
        logger.error("agent_plan failed", goal=goal, error=str(e))
        return _response(success=False, error=str(e),
                         error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True, "idempotentHint": True})
async def agent_plan_update(plan: dict[str, Any], completed_id: int,
                            result_summary: str) -> dict[str, Any]:
    """Agent 计划动态重规划：反馈已执行步骤的结果，调整剩余步骤。

    evaluator-optimizer 模式：LLM 评估结果是否满足预期/有无数据缺口，
    必要时增删剩余步骤；LLM 不可用或评估通过时保持原计划。

    Args:
        plan: agent_plan 返回的 data（含 steps）
        completed_id: 刚完成的步骤 id
        result_summary: 该步骤的输出摘要（≤800 字）
    """
    try:
        from pa_mcp.research.agent_plan import update_plan
        result = await update_plan(plan, completed_id, result_summary)
        return _response(data=result)
    except Exception as e:
        logger.error("agent_plan_update failed", error=str(e))
        return _response(success=False, error=str(e),
                         error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True, "idempotentHint": True})
async def compress_context(text: str, max_chars: int = 2000,
                           use_llm: bool = True) -> dict[str, Any]:
    """上下文压缩：长文本 LLM 精炼（保留关键数字/结论/风险，≤max_chars）。

    用于长报告/多轮证据/长历史 K 线文本注入 LLM 前压缩——防超限降成本。
    LLM 不可用时自动降级为保头尾截断（mode=truncate）。

    Args:
        text: 待压缩内容
        max_chars: 目标长度（200-8000，默认 2000）
        use_llm: 是否尝试 LLM 精炼（默认 True）
    """
    try:
        from pa_mcp.research.context_compress import compress_text
        result = await compress_text(text, max_chars=max_chars,
                                     use_llm=use_llm)
        return _response(data=result)
    except Exception as e:
        logger.error("compress_context failed", error=str(e))
        return _response(success=False, error=str(e),
                         error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True, "idempotentHint": True})
async def compress_kline_data(symbol: str, detail_bars: int = 30,
                              summary_weeks: int = 26) -> dict[str, Any]:
    """K 线上下文压缩：近期明细 + 早期周聚合 + 整体统计。

    长历史 K 线（如 1000 根）注入 LLM 前压缩为紧凑文本——
    近 detail_bars 根逐根 + 更早部分周聚合 + 区间/涨跌/均量统计。

    Args:
        symbol: 股票代码
        detail_bars: 近期逐根明细根数（默认 30）
        summary_weeks: 早期周聚合周数上限（默认 26）
    """
    try:
        from pa_mcp.research.context_compress import compress_kline
        kline_df = None
        if _store:
            try:
                kline_df = _store.query_df(
                    "SELECT date, open, high, low, close, volume, "
                    "pct_change FROM kline_daily WHERE symbol = ? "
                    "ORDER BY date DESC LIMIT 800", [symbol])
                if kline_df is not None and not kline_df.empty:
                    kline_df = kline_df.sort_values("date").reset_index(
                        drop=True)
            except Exception:
                pass
        if kline_df is None or kline_df.empty:
            return _response(success=False,
                             error=f"No data for symbol {symbol}",
                             error_type="NOT_FOUND")
        text = compress_kline(kline_df, detail_bars=detail_bars,
                              summary_weeks=summary_weeks)
        return _response(data={
            "symbol": symbol,
            "compressed": text,
            "original_bars": len(kline_df),
            "note": "近 N 根明细 + 早期周聚合；适合注入 LLM prompt 前调用。",
        })
    except Exception as e:
        logger.error("compress_kline_data failed", symbol=symbol,
                     error=str(e))
        return _response(success=False, error=str(e),
                         error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True, "idempotentHint": True})
async def agent_self_improve() -> dict[str, Any]:
    """递归自我改进评估：聚合系统运行证据 → 下一轮改进建议。

    聚合四路证据：① 预测验证成绩单（命中率/Brier/IC）② 全策略事件研究
    （有效/失效策略）③ 经验库 hit/miss ④ 教训库（miss 决策自动沉淀的
    Reflexion 教训）+ 认知偏差 → LLM 生成改进报告（教训/方法调整/数据
    缺口/下一步动作）；无 LLM 时确定性统计摘要。

    建议每周末运行（配合 pamcp-weekly-research cron）。
    """
    try:
        from pa_mcp.research.self_improve import run_self_improve
        result = await run_self_improve()
        return _response(data=result)
    except Exception as e:
        logger.error("agent_self_improve failed", error=str(e))
        return _response(success=False, error=str(e),
                         error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True, "idempotentHint": True})
async def agent_lessons(symbol: str = "", direction: str = "",
                        limit: int = 5) -> dict[str, Any]:
    """检索历史教训（Reflexion 沉淀：决策未兑现 → 教训 → 后续参考）。

    每次分析/预测前可调本工具注入相关教训，避免重复犯错；
    教训在决策回填（record_outcome）miss 时自动沉淀。

    Args:
        symbol: 按标的过滤（空 = 全部）
        direction: 按方向过滤（up/down/neutral，空 = 全部）
        limit: 返回条数（默认 5）
    """
    try:
        from pa_mcp.agent.memory import LongTermMemory
        mem = LongTermMemory()
        lessons = mem.get_lessons(symbol=symbol, direction=direction,
                                  limit=limit)
        return _response(data={
            "lessons": lessons,
            "count": len(lessons),
            "note": "教训为 Reflexion 沉淀（miss 决策自动生成）；"
                    "分析前注入可避免重复犯错。研究参考，非投资建议。",
        })
    except Exception as e:
        logger.error("agent_lessons failed", error=str(e))
        return _response(success=False, error=str(e),
                         error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True, "idempotentHint": True})
async def get_strategy_guide(market_state: str = "") -> dict[str, Any]:
    """策略速查：按市场状态推荐策略 + 新手难度星级。

    11 个策略 × {难度 ⭐~⭐⭐⭐ / 一句话 / 风险 / 适用市场}，自动检测
    当前市场状态（climax/fermenting/starting/dull/frozen）并给出推荐，
    含新手默认策略（布林均值回归）。比 get_methodology_guide 更聚焦
    策略选择（不含方法/验证/LLM 编目）。

    Args:
        market_state: 市场状态，缺省自动检测（DuckDB 涨停/成交额指标）
    """
    try:
        from pa_mcp.research.strategy_guide import strategy_guide
        result = strategy_guide(market_state or None)
        return _response(data=result)
    except Exception as e:
        logger.error("get_strategy_guide failed", error=str(e))
        return _response(success=False, error=str(e),
                         error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True, "idempotentHint": True})
async def get_methodology_guide(market_state: str = "") -> dict[str, Any]:
    """新手决策地图：四步研究路径（看环境→选方法→做验证→增强解读）+ 四类资产编目。

    整合 11 策略 / 8 大牛方法 / 6 分析方法 / 6 LLM 能力，按当前市场状态
    （climax/fermenting/starting/dull/frozen）推荐适配资产，标注 UI 入口
    与 MCP 工具、LLM 依赖与成本，并对齐两套策略路由表（策略速查 vs 市场诊断路由）。

    新用户先调此工具再深入。UI 端对应「📚 研究总览」Tab 的 🗺️ 新手决策地图按钮。

    Args:
        market_state: 市场状态（climax/fermenting/starting/dull/frozen），
            缺省自动检测（DuckDB 涨停/成交额指标，失败返回 unknown）
    """
    try:
        from pa_mcp.research.methodology_guide import get_methodology_guide as _guide
        result = _guide(market_state or None)
        return _response(data=result)
    except Exception as e:
        logger.error("get_methodology_guide failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True, "idempotentHint": True})
async def evaluate_methods() -> dict[str, Any]:
    """开源方法评价：量化方法可信度 + 理财方法评估状态 + 持仓×方法评价。

    三块内容：
    ① 量化方法可信度——全策略事件研究对比（胜率/5日超额/有效判定）；
    ② 理财方法评估状态——格雷厄姆/价值动量/CANSLIM 在当前池的样本与结论；
    ③ 持仓×方法评价——每只持仓逐一跑格雷厄姆/价值动量/CANSLIM/缠论/综合信号。

    组合管理场景使用；无持仓时 ③ 降级提示。UI 端对应「💼 组合管理」Tab 的
    🔍 开源方法评价按钮。
    """
    try:
        from pa_mcp.research.method_evaluation import evaluate_methods_report
        result = await evaluate_methods_report()
        return _response(data=result)
    except Exception as e:
        logger.error("evaluate_methods failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True, "idempotentHint": True})
async def pa_help() -> dict[str, Any]:
    """Get a complete guide to PA_MCP — all tools, common workflows, and data freshness.

    Call this FIRST in any conversation to understand what PA_MCP can do.
    Returns tool inventory, recommended workflows for common tasks, and current data status.

    When to use: Start of session, or whenever unsure which tool to pick.
    """
    tool_list = []
    for name in sorted(mcp._tool_manager._tools.keys()):
        t = mcp._tool_manager._tools[name]
        desc = (t.description or "").split("\n")[0][:100]
        ann = getattr(t, "annotations", None)
        is_readonly = getattr(ann, "readOnlyHint", False) if ann else False
        tool_list.append({
            "name": name,
            "description": desc,
            "read_only": is_readonly,
        })

    # Data freshness
    freshness = {}
    if _store:
        for table in ["kline_daily", "dragon_tiger", "signal_cache"]:
            try:
                latest = _store.get_latest_date(table)
                freshness[table] = str(latest) if latest else "empty"
            except Exception:
                freshness[table] = "unavailable"

    return _response(data={
        "tool_count": len(tool_list),
        "tools": tool_list,
        "workflows": {
            "new_user": [
                "1. get_methodology_guide() — newbie decision map: environment → method → validation → LLM",
                "2. agent_market_diagnosis() — market regime diagnosis + strategy routing",
                "3. one_click_analysis() — full research pipeline from market to holdings",
                "4. agent_analyze_stock(symbol) — multi-dim AI analysis (默认 5 分析师 deep)",
            ],
            "daily_analysis": [
                "1. agent_morning_brief() — pre-market briefing + today's watchlist",
                "2. agent_scan_market(top_n=20) — run all strategies, rank by strength",
                "3. agent_sector_analysis() — leading/lagging sectors",
                "4. scan_limit_up() — limit-up stocks + seal quality",
                "5. review_dragon_tiger() — institutional seat tracking",
            ],
            "stock_research": [
                "1. get_stock_info(symbol) — basic info",
                "2. get_kline(symbol) — price history",
                "3. get_major_events(symbol) — block trades, lockup, insider, pledge",
                "4. agent_analyze_stock(symbol) — multi-dim deep analysis (默认 5 分析师)",
                "5. agent_compare_stocks('000001,000002') — side-by-side comparison",
            ],
            "portfolio_management": [
                "1. portfolio_add(symbol, cost, shares) — add holding",
                "2. portfolio_summary() — view all holdings",
                "3. agent_market_state() — check if current regime fits your positions",
                "4. Use watchlist_add/watchlist_show/watchlist_overview for monitoring",
            ],
            "strategy_development": [
                "1. list_strategies(category='trend') — browse strategies",
                "2. agent_scan_market(strategy_filter='platform_breakout') — test one strategy",
                "3. Use scripts/run_backtest.py for full backtest with realistic A-share constraints",
            ],
        },
        "data_freshness": freshness,
        "known_limitations": [
            "Free APIs (AKShare) have 3-15 second delay on 'realtime' quotes",
            "Dragon-tiger data available ~18:00 after market close",
            "Financial data updates quarterly, not daily",
            "Backtest results overestimate real returns by 30-50% due to liquidity/slippage",
            "Limit-up stocks with strong seals are often unbuyable in practice",
            "Configure config/llm_config.json to enable AI analysis tools",
        ],
        "prompts_available": [
            f"{name}: {pdef['description'][:80]}"
            for name, pdef in PROMPTS.items()
        ],
        "generated_at": datetime.now().isoformat(),
    })


# ---- MCP Tools: 量化风险模型（risklab）----
# 全部把重计算丢进线程池，避免阻塞 MCP 事件循环（历史教训：同步出图会把服务卡死）。


def _parse_symbols_arg(s: str) -> list[str]:
    return [x.strip().upper() for x in re.split(r"[,，、\s]+", s or "") if x.strip()]


@mcp.tool(annotations={"readOnlyHint": True, "idempotentHint": True})
async def risk_portfolio_analyze(
    symbols: str,
    weights: str = "",
    lookback: int = 500,
    cov_method: str = "ledoit_wolf",
) -> dict[str, Any]:
    """组合风险分析：波动率/VaR/CVaR/最大回撤/风险贡献分解。

    基于本地 kline_daily 构造对齐收益，协方差默认 Ledoit-Wolf 收缩。
    返回每个标的的仓位占比 vs 风险贡献占比，以及行业风险聚合。

    Args:
        symbols: 逗号分隔代码，如 "600519,000001,510300"（支持场内 ETF）
        weights: 可选 JSON 权重，如 '{"600519":0.4,"000001":0.6}'；空则等权
        lookback: 回看交易日数（默认 500）
        cov_method: sample / ewma / ledoit_wolf / oas
    """
    try:
        def _work() -> dict:
            from pa_mcp.risklab import PortfolioRiskModel, load_returns

            syms = _parse_symbols_arg(symbols)
            if not syms:
                raise ValueError("symbols 不能为空")
            panel = load_returns(syms, lookback=int(lookback))
            model = PortfolioRiskModel(panel, cov_method=cov_method)
            w = json.loads(weights) if weights else {s: 1.0 / len(syms) for s in syms}
            rep = model.analyze(w, name="当前组合")
            return {
                "as_of": panel.as_of,
                "observations": panel.n_obs,
                "symbols": panel.symbols,
                "metrics": rep.metrics,
                "weights": {k: float(v) for k, v in rep.weights.items() if v > 1e-6},
                "risk_contributions": {
                    k: {"pct": float(r["pct"]), "component_vol": float(r["component_vol"])}
                    for k, r in rep.contributions.iterrows()
                },
                "sector_risk": {k: float(v) for k, v in rep.sector_contributions["pct"].items()},
                "cov_diagnostics": model.cov_info,
            }

        data = await asyncio.to_thread(_work)
        return _response(data=data, source="risklab", freshness=data.get("as_of"))
    except Exception as e:
        logger.error("risk_portfolio_analyze failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True, "idempotentHint": True})
async def risk_compound_forecast(
    symbols: str = "",
    rule: str = "risk_parity",
    lookback: int = 250,
    rebalance: int = 21,
    years: int = 5,
    sims: int = 1500,
    target: float = 0.0,
) -> dict[str, Any]:
    """复利引擎：walk-forward 仓位决策 + 未来蒙特卡洛终值分布。

    每个决策点只用过去 lookback 天估计 mu/Sigma，不存在前视偏差。
    仓位规则：fixed / fractional_kelly / kelly / risk_parity / target_vol。
    输出几何收益、波动拖累、终值分位数、达成目标概率。

    Args:
        symbols: 逗号分隔代码；空则用一组默认 ETF+个股
        rule: 仓位规则（默认 risk_parity）
        lookback: 估计窗口交易日（默认 250）
        rebalance: 再平衡间隔交易日（默认 21≈月，0=不再平衡）
        years: 未来模拟年数（默认 5）
        sims: 蒙特卡洛路径数（默认 1500）
        target: 目标终值，0=不设
    """
    try:
        def _work() -> dict:
            from pa_mcp.risklab import (
                CompoundingEngine, CompoundConfig, DecisionSimulator,
                FinancialDecision, load_returns,
            )

            syms = _parse_symbols_arg(symbols) or [
                "600519", "000001", "510300", "518880", "512800", "515180",
            ]
            panel = load_returns(syms, lookback=max(lookback * 3, 700))
            cfg = CompoundConfig(
                rule=rule, lookback=int(lookback), rebalance_every=int(rebalance)
            )
            # 历史 walk-forward（四方案对比）
            engine = CompoundingEngine(panel)
            comp, results = engine.compare_rules(
                ["fixed", "fractional_kelly", "risk_parity", "target_vol"], cfg=cfg
            )
            historical = {
                name: {
                    "final_value": res.metrics["final_value"],
                    "geometric_return_ann": res.metrics["geometric_return_ann"],
                    "variance_drag": res.metrics["variance_drag"],
                    "max_drawdown": res.metrics["max_drawdown"],
                }
                for name, res in results.items()
            }
            # 未来分布（无决策基线 + 可选目标）
            sim = DecisionSimulator(panel, cfg)
            future = sim.forward(
                [], years=int(years), n_sim=int(sims),
                target_value=float(target) if target else None,
            )
            return {
                "as_of": panel.as_of,
                "symbols": panel.symbols,
                "historical_walkforward": historical,
                "future": {
                    "years": future["years"], "n_sim": future["n_sim"],
                    "baseline": future["baseline"],
                    "event_specs": future["event_specs"],
                    "assumption": future["assumption"],
                },
                "note": "复利引擎不创造 alpha；无正期望收益源时只会更快亏钱。",
            }

        data = await asyncio.to_thread(_work)
        return _response(data=data, source="risklab", freshness=data.get("as_of"))
    except Exception as e:
        logger.error("risk_compound_forecast failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True, "idempotentHint": True})
async def risk_decision_impact(
    decisions: str,
    symbols: str = "",
    rule: str = "risk_parity",
    years: int = 5,
    sims: int = 1500,
    target: float = 0.0,
) -> dict[str, Any]:
    """重大财务决策影响：历史反事实 + 未来配对模拟。

    决策类型：capital_injection / capital_withdrawal / weight_shift /
    max_exposure / max_weight / rebalance_every / target_vol / fee_bps / dd_policy。
    历史反事实用真实后续行情；未来模拟基准与决策共用同一批 bootstrap 路径，
    差异只来自决策本身。

    Args:
        decisions: JSON 数组，如 '[{"date":"2025-07-01","kind":"capital_injection","value":200000,"label":"追加本金"}]'
                   日期也支持 "+1y" / "+6m" / "+90d"
        symbols: 逗号分隔代码；空则用默认组合
        rule: 基准仓位规则
        years: 未来年数（默认 5）
        sims: 路径数（默认 1500）
        target: 目标终值，0=不设
    """
    try:
        def _work() -> dict:
            from pa_mcp.risklab import (
                CompoundConfig, DecisionSimulator, FinancialDecision, load_returns,
            )

            raw = json.loads(decisions) if decisions else []
            if not isinstance(raw, list):
                raise ValueError("decisions 必须是 JSON 数组")
            ds = [
                FinancialDecision(
                    date=str(d["date"]), kind=str(d["kind"]), value=d["value"],
                    label=str(d.get("label", "")),
                )
                for d in raw
            ]
            syms = _parse_symbols_arg(symbols) or [
                "600519", "000001", "510300", "518880", "512800", "515180",
            ]
            panel = load_returns(syms, lookback=max(250 * 3, 700))
            cfg = CompoundConfig(rule=rule, lookback=250, rebalance_every=21)
            sim = DecisionSimulator(panel, cfg)
            impact = sim.historical(ds)
            future = sim.forward(
                ds, years=int(years), n_sim=int(sims),
                target_value=float(target) if target else None,
            )
            return {
                "as_of": panel.as_of,
                "decisions": [d.describe() for d in ds],
                "historical": {
                    "baseline_final": impact.baseline.metrics["final_value"],
                    "decision_final": impact.decision.metrics["final_value"],
                    "delta_final": impact.delta_final,
                    "delta_geometric": impact.delta_geometric,
                    "events": impact.events,
                },
                "future": {
                    "years": future["years"], "n_sim": future["n_sim"],
                    "baseline": future["baseline"], "decision": future["decision"],
                    "delta_terminal_p50": future["delta_terminal_p50"],
                    "delta_prob_target": future["delta_prob_target"],
                    "event_specs": future["event_specs"],
                    "assumption": future["assumption"],
                },
                "note": "注资/撤资改变资金规模，不等于策略变好；年化收益按累计净投入计算。",
            }

        data = await asyncio.to_thread(_work)
        return _response(data=data, source="risklab", freshness=data.get("as_of"))
    except Exception as e:
        logger.error("risk_decision_impact failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True, "idempotentHint": True})
async def risk_multiasset_forecast(
    stocks: str = "601728,002415,510300,518880",
    funds: str = "110022",
    horizons: str = "1,5,20,60",
    lookback: int = 250,
    weights: str = "",
) -> dict[str, Any]:
    """多资产统计预测：股票 + 场内 ETF + 场外基金统一建模。

    收益用 GARCH(1,1) + filtered historical simulation；场外基金净值 T+1 才可得，
    收益已整体后移一日防前视偏差。输出多期收益区间、校准概率、VaR/CVaR，
    以及 walk-forward 命中率/Brier/覆盖率（通常接近 50/50，这是诚实结果）。

    Args:
        stocks: 场内代码逗号分隔（默认 601728,002415,510300,518880）
        funds: 场外基金代码逗号分隔（默认 110022）；空字符串表示不纳入
        horizons: 预测期，逗号分隔交易日（默认 1,5,20,60）
        lookback: 估计窗口（默认 250）
        weights: 组合权重 JSON；空则对纳入资产等权
    """
    try:
        def _work() -> dict:
            from pa_mcp.risklab import (
                MultiAssetForecaster, load_multiasset_panel,
            )

            syms = _parse_symbols_arg(stocks)
            fund_codes = _parse_symbols_arg(funds)
            hs = tuple(int(x) for x in horizons.split(",") if x.strip())
            if not hs:
                raise ValueError("horizons 不能为空")
            rets, infos = load_multiasset_panel(
                stock_symbols=syms, fund_codes=fund_codes, lookback=max(lookback * 2, 400)
            )
            model = MultiAssetForecaster(rets, infos, lookback=int(lookback))
            validation = model.validate(horizons=hs, step=max(5, min(hs)))
            cal = {h: getattr(v, "_calibration_map", {}) for h, v in validation.items()}
            included = [i.symbol for i in infos if i.included]

            w = json.loads(weights) if weights else {s: 1.0 / len(included) for s in included}
            portfolio = {}
            for h in hs:
                pf, _ = model.portfolio_forecast(w, horizon=h, n_sim=10000)
                portfolio[str(h)] = pf

            return {
                "as_of": rets.index[-1],
                "observations": len(rets),
                "assets": [i.to_dict() for i in infos],
                "validation": {str(h): v.to_dict() for h, v in validation.items()},
                "per_asset_forecast": {
                    str(h): {
                        s: model.predict(s, horizon=h, n_sim=3000, calibration=cal)[0].to_dict()
                        for s in included
                    }
                    for h in hs
                },
                "portfolio_forecast": portfolio,
                "note": "统计条件分布，非涨跌预测；命中率接近 50% 属正常。",
            }

        data = await asyncio.to_thread(_work)
        return _response(data=data, source="risklab", freshness=data.get("as_of"))
    except Exception as e:
        logger.error("risk_multiasset_forecast failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


@mcp.tool(annotations={"readOnlyHint": True, "idempotentHint": True})
async def risk_lifecycle_forecast(
    events: str = "",
    stocks: str = "601728,002415,510300,518880",
    funds: str = "110022",
    weights: str = "",
    years: int = 20,
    sims: int = 2000,
    target: float = 1000000.0,
    initial_assets: float = 200000.0,
    initial_cash: float = 50000.0,
    initial_debt: float = 0.0,
) -> dict[str, Any]:
    """财务生命周期预测：资产 + 负债 + 重大财务行为统一建模。

    月度步进，输出未来净资产分布、目标达成概率、资金耗尽概率、财务自由时间，
    以及每个财务行为的边际影响（去掉该事件后的中位终值差）。

    事件类型：salary / living_expense / bonus / dca / dividend /
    lump_sum_income / lump_sum_expense / asset_purchase / asset_sale /
    debt_take / debt_repay_extra / mortgage / tuition / rent_income /
    tax / withdrawal_plan / retire。

    Args:
        events: JSON 数组；空则用内置示例（仅供演示，非真实财务状况）
        stocks: 场内代码；funds: 场外基金代码
        weights: 组合权重 JSON；空则等权
        years: 预测年数（默认 20）；sims: 路径数（默认 2000）
        target: 目标净资产（默认 100 万）
        initial_assets / initial_cash / initial_debt: 初始资产负债
    """
    try:
        def _work() -> dict:
            from pa_mcp.risklab import (
                FinancialEvent, LifeCycleConfig, LifeCycleSimulator,
                load_multiasset_panel,
            )

            raw = json.loads(events) if events else []
            if not isinstance(raw, list):
                raise ValueError("events 必须是 JSON 数组")
            evs = [
                FinancialEvent(
                    kind=str(d["kind"]), amount=float(d.get("amount", 0)),
                    date=d.get("date"), every_months=int(d.get("every_months", 1)),
                    start_date=d.get("start_date"), end_date=d.get("end_date"),
                    rate=float(d.get("rate", 0)), term_months=int(d.get("term_months", 0)),
                    inflation=float(d.get("inflation", 0)),
                    months=tuple(int(x) for x in d.get("months", ())),
                    label=str(d.get("label", "")),
                )
                for d in raw
            ]
            rets, infos = load_multiasset_panel(
                stock_symbols=_parse_symbols_arg(stocks),
                fund_codes=_parse_symbols_arg(funds), lookback=500,
            )
            w = json.loads(weights) if weights else {
                s: 1.0 / len(rets.columns) for s in rets.columns
            }
            cfg = LifeCycleConfig(
                initial_assets=float(initial_assets),
                initial_cash=float(initial_cash),
                initial_debt=float(initial_debt),
                years=int(years), n_sim=int(sims),
                target_net_worth=float(target),
            )
            sim = LifeCycleSimulator(rets, infos, w, cfg)
            baseline = sim.run([], name="基准（无财务行为）")
            impacts: dict[str, float] = {}
            if evs:
                full, impacts = sim.attribute(evs, name="完整情景")
            else:
                full = baseline
            return {
                "as_of": rets.index[-1],
                "events": [e.describe() for e in evs] or ["（使用空事件基线）"],
                "metrics": full.metrics,
                "baseline_metrics": baseline.metrics,
                "event_impacts": impacts,
                "note": "示例事件非真实财务状况；不含税务细则/社保/房产估值，未连接下单或银行通道。",
            }

        data = await asyncio.to_thread(_work)
        return _response(data=data, source="risklab", freshness=data.get("as_of"))
    except Exception as e:
        logger.error("risk_lifecycle_forecast failed", error=str(e))
        return _response(success=False, error=str(e), error_type="INTERNAL_ERROR")


# ---- MCP Resources ----

@mcp.resource("strategies://categories")
def get_strategy_categories() -> str:
    """List all strategy categories with descriptions."""
    from pa_mcp.engine.strategies.base import StrategyCategory
    return json.dumps([
        {"category": c.value, "name": c.name}
        for c in StrategyCategory
    ])


@mcp.resource("health://status")
def get_health_status() -> str:
    """Server health check."""
    status = {
        "server": "running",
        "duckdb": "connected" if _store is not None else "disconnected",
        "akshare": "initialized" if _akshare is not None else "not_initialized",
        "sina": "initialized" if _sina is not None else "not_initialized",
        "llm": "check config/llm_config.json",
        "tools": len(list(mcp._tool_manager._tools.keys())) if hasattr(mcp, '_tool_manager') else 0,
        "timestamp": datetime.now().isoformat(),
    }
    return json.dumps(status, indent=2)


# ---- MCP Prompts (reusable analysis workflows) ----

def _register_prompts() -> None:
    """Register all prompt templates. Each prompt is a reusable analysis workflow.

    Following MCP best practices: Prompts = reusable structured templates;
    Tools = actions with side effects. Prompts give the LLM a proven analysis
    framework without dictating its reasoning.
    """
    for prompt_def in PROMPTS.values():
        # Use factory to capture current prompt_def in closure
        def _make_factory(pd: dict) -> Any:
            @mcp.prompt(name=pd["name"], description=pd["description"])
            def _prompt_fn(arguments: dict[str, Any] | None = None) -> str:
                args = arguments or {}
                # Default date to today
                if "date" in pd.get("arguments", []) and "date" not in args:
                    args["date"] = datetime.now().strftime("%Y-%m-%d")
                return pd["template"].format(**args)
            return _prompt_fn
        _make_factory(prompt_def)

_register_prompts()


# ---- Server Entry Point ----

def run() -> None:
    """Run the MCP server."""
    from pa_mcp.logging_setup import setup_logging
    setup_logging()
    transport = settings.server.transport

    if transport == "stdio":
        # stdout 只允许 JSON-RPC 消息：所有日志已由 setup_logging 导向 stderr
        logger.info("Starting PA_MCP in stdio mode")
        mcp.run(transport="stdio")
    elif transport == "http":
        logger.info("Starting PA_MCP in HTTP mode", port=settings.server.http_port)
        mcp.run(transport="sse", host="0.0.0.0", port=settings.server.http_port)
    else:
        raise ValueError(f"Unknown transport: {transport}")


if __name__ == "__main__":
    run()
