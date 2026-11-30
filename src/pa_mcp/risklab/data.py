"""步骤 2.1：从本地 DuckDB 构造对齐的日收益面板。

设计约束：
- 不直接 duckdb.connect()，统一走 DuckDBStore（gateway 模式自动走本地 RPC）。
- 所有 SQL 都是参数化查询，symbol 列表由占位符拼出。
- 输出带 as_of，防止把旧数据说成今日行情。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from ..data.store import DuckDBStore

TRADING_DAYS_PER_YEAR = 252


@dataclass
class ReturnPanel:
    """对齐后的收益面板。

    prices / returns 的 index 是 'YYYY-MM-DD' 字符串，columns 是 symbol。
    """

    prices: pd.DataFrame
    returns: pd.DataFrame
    as_of: str
    symbols: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)
    source: str = "kline_daily(close)"

    @property
    def n_obs(self) -> int:
        return int(len(self.returns))

    @property
    def shape(self) -> tuple[int, int]:
        return self.returns.shape

    def summary(self) -> dict:
        return {
            "as_of": self.as_of,
            "symbols": list(self.symbols),
            "dropped": list(self.dropped),
            "observations": self.n_obs,
            "source": self.source,
            "start": str(self.returns.index[0]) if self.n_obs else None,
            "end": str(self.returns.index[-1]) if self.n_obs else None,
        }


def _clean_symbols(symbols: Iterable[str] | str | None) -> list[str]:
    if symbols is None:
        return []
    if isinstance(symbols, str):
        raw = symbols.replace("，", ",").replace(" ", ",").split(",")
    else:
        raw = list(symbols)
    out: list[str] = []
    for s in raw:
        s = str(s).strip().upper()
        if s and s not in out:
            out.append(s)
    return out


def load_returns(
    symbols: Iterable[str] | str | None = None,
    lookback: int = 500,
    end_date: str | None = None,
    min_rows: int = 60,
    store: DuckDBStore | None = None,
    max_abs_return: float = 1.0,
) -> ReturnPanel:
    """读取本地 kline_daily 并构造共同交易日的收益面板。

    Args:
        symbols: 6 位代码列表或逗号分隔字符串。None = 库内全部标的（可能较多，慎用）。
        lookback: 最多使用最近多少个交易日。
        end_date: 截止日期 'YYYY-MM-DD' / 'YYYYMMDD'，None = 库内最新。
        min_rows: 有效样本不足该数量的标的被剔除。
        store: 可注入 DuckDBStore（测试用临时库）。
        max_abs_return: 单日绝对收益超过该值视为异常（除权/坏数据）并剔除该行。

    Returns:
        ReturnPanel。若 symbols=None，先查询库内标的数最多的前 N 只。
    """
    st = store or DuckDBStore()
    syms = _clean_symbols(symbols)

    if not syms:
        top = st.query_df(
            "SELECT symbol FROM kline_daily GROUP BY symbol "
            "ORDER BY count(*) DESC LIMIT 80"
        )
        syms = [str(x) for x in top["symbol"].tolist()]
    if not syms:
        raise ValueError("kline_daily 中没有可用标的，请先运行数据更新")

    ph = ",".join("?" for _ in syms)
    params: list[object] = list(syms)

    date_clause = ""
    if end_date:
        ed = str(end_date).replace("-", "")
        if len(ed) == 8:
            ed = f"{ed[:4]}-{ed[4:6]}-{ed[6:]}"
        date_clause = " AND CAST(date AS VARCHAR) <= ?"
        params.append(ed)

    sql = (
        "SELECT symbol, CAST(date AS VARCHAR) AS d, close, COALESCE(volume,0) AS volume "
        "FROM kline_daily "
        f"WHERE symbol IN ({ph}) AND close > 0 AND volume > 0{date_clause} "
        "ORDER BY symbol, d"
    )
    df = st.query_df(sql, params)
    if df.empty:
        raise ValueError("所选标的在 kline_daily 中没有有效行情")

    df["d"] = df["d"].astype(str).str.slice(0, 10)
    df = df.drop_duplicates(["symbol", "d"], keep="last")

    # 共同交易日：先取全样本最近的 lookback 个日期，再透视。
    dates = sorted(df["d"].unique())
    if lookback and lookback > 0:
        dates = dates[-int(lookback) :]
    df = df[df["d"].isin(dates)]
    if len(dates) < 2:
        raise ValueError("有效交易日不足 2 天，无法估计协方差")

    prices = df.pivot(index="d", columns="symbol", values="close").sort_index()
    prices = prices.astype(float)

    # 异常收益（除权/坏数据）整行置 NaN，后续 dropna 丢弃该日所有标的。
    rets = prices.pct_change()
    rets = rets.mask(rets.abs() > max_abs_return)

    keep = [c for c in rets.columns if int(rets[c].notna().sum()) >= min_rows]
    dropped = [c for c in prices.columns if c not in keep]
    prices = prices[keep]
    rets = rets[keep].dropna(how="any")
    if rets.empty or rets.shape[1] < 2:
        raise ValueError("对齐后没有足够的共同交易日或标的（至少需要 2 只）")

    return ReturnPanel(
        prices=prices,
        returns=rets,
        as_of=str(rets.index[-1]),
        symbols=list(rets.columns),
        dropped=dropped,
    )


def sector_map(
    symbols: Iterable[str], store: DuckDBStore | None = None
) -> dict[str, str]:
    """从 stock_basic 读取 symbol -> 行业（找不到时返回 '未分类'）。"""
    syms = _clean_symbols(symbols)
    if not syms:
        return {}
    st = store or DuckDBStore()
    ph = ",".join("?" for _ in syms)
    try:
        df = st.query_df(
            f"SELECT symbol, COALESCE(NULLIF(industry,''), NULLIF(sector,''), '未分类') AS ind "
            f"FROM stock_basic WHERE symbol IN ({ph})",
            list(syms),
        )
    except Exception:
        return {s: "未分类" for s in syms}
    got = {str(r.symbol): str(r.ind) for r in df.itertuples()}
    return {s: got.get(s, "未分类") for s in syms}


def from_returns_frame(
    returns: pd.DataFrame, as_of: str | None = None, source: str = "user-supplied"
) -> ReturnPanel:
    """直接用外部收益 DataFrame 构造面板（测试或离线分析用）。"""
    if returns.empty or returns.shape[1] < 2:
        raise ValueError("returns 至少需要 2 列")
    r = returns.copy()
    r.index = [str(x)[:10] for x in r.index]
    r = r.astype(float).sort_index()
    return ReturnPanel(
        prices=(1.0 + r).cumprod(),
        returns=r,
        as_of=as_of or str(r.index[-1]),
        symbols=list(r.columns),
        source=source,
    )
