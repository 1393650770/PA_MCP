"""多资产统计预测：股票 + 场内 ETF + 场外基金。

核心约束：场外基金净值 T 日 T+1 才公布，收益序列必须整体后移一日才能对齐，
否则回测会用未来数据，命中率虚高。详见 docs/risk-model/10-multiasset-forecast.md。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from .data import ReturnPanel, load_returns, sector_map
from .estimation import TRADING_DAYS_PER_YEAR, covariance, ewma_weights
from .measures import cvar_historical, var_historical
from ..data.store import DuckDBStore

AssetKind = Literal["stock", "etf", "otc_fund", "index"]
FUND_CACHE_DIR = Path(__file__).resolve().parents[3] / "data" / "risklab" / "fund_nav"


@dataclass
class AssetInfo:
    symbol: str
    kind: AssetKind
    source: str
    start: str | None = None
    end: str | None = None
    observations: int = 0
    lagged: bool = False
    included: bool = True
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ForecastResult:
    symbol: str
    horizon: int
    mu: float
    vol: float
    var95: float
    cvar95: float
    q05: float
    q50: float
    q95: float
    prob_up_raw: float
    prob_up_calibrated: float
    method: str = "garch_fhs"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ValidationResult:
    horizon: int
    direction_hit_rate: float
    brier_score: float
    coverage_95: float
    vol_mae: float
    n_predictions: int
    interval_scale: float = 1.0
    calibration_curve: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# ----------------------------------------------------------------------
# 数据获取
# ----------------------------------------------------------------------
def classify_symbol(symbol: str, is_fund: bool = False) -> AssetKind:
    s = str(symbol).strip().upper()
    if is_fund or s.startswith("OF") or s.startswith("FUND:"):
        return "otc_fund"
    if s.startswith("SH") or s.startswith("SZ"):
        return "index"
    digits = "".join(c for c in s if c.isdigit())
    if digits.startswith(("51", "52", "56", "58", "15", "16")) and len(digits) == 6:
        return "etf"
    return "stock"


def fetch_fund_nav(
    code: str,
    use_cache: bool = True,
    max_age_days: int = 3,
) -> pd.DataFrame:
    """拉取场外基金单位净值；失败时抛异常，由调用方显式标注为不可用。"""
    raw_code = str(code).strip().upper().replace("OF", "").replace("FUND:", "")
    FUND_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = FUND_CACHE_DIR / f"{raw_code}.csv"

    if use_cache and cache.exists():
        age = (pd.Timestamp.now() - pd.Timestamp.fromtimestamp(cache.stat().st_mtime)).days
        if age <= max_age_days:
            df = pd.read_csv(cache, parse_dates=["净值日期"])
            if not df.empty:
                return df

    import akshare as ak

    df = ak.fund_open_fund_info_em(symbol=raw_code, indicator="单位净值走势")
    if df is None or df.empty:
        raise ValueError(f"基金 {raw_code} 没有净值数据")
    df = df.copy()
    df["净值日期"] = pd.to_datetime(df["净值日期"])
    df = df[["净值日期", "单位净值"]].dropna().sort_values("净值日期")
    df = df.drop_duplicates("净值日期", keep="last")
    if use_cache:
        df.to_csv(cache, index=False, encoding="utf-8")
    return df


def _fund_return_series(code: str, lookback: int) -> tuple[pd.Series, AssetInfo]:
    try:
        df = fetch_fund_nav(code)
    except Exception as e:
        return pd.Series(dtype=float), AssetInfo(
            symbol=str(code), kind="otc_fund", source="akshare", included=False,
            note=f"净值拉取失败: {type(e).__name__} {str(e)[:80]}",
        )
    s = df.set_index("净值日期")["单位净值"].astype(float).sort_index()
    s = s.iloc[-max(lookback * 2, 300) :]
    r = s.pct_change().dropna()

    # 关键：T 日净值 T+1 才可得 —— 收益整体后移一个交易日。
    r.index = r.index + pd.offsets.BDay(1)
    # 历史周频/日频混排时，多个原始日期可能映射到同一可用日，保留最后一个。
    r = r[~r.index.duplicated(keep="last")]
    weekly = int((pd.Series(pd.to_datetime(r.index)).diff().dt.days > 4).sum())
    r.index = [str(d)[:10] for d in r.index]
    info = AssetInfo(
        symbol=str(code), kind="otc_fund", source="akshare(单位净值)",
        start=str(s.index[0])[:10], end=str(s.index[-1])[:10],
        observations=int(len(r)), lagged=True,
        note=f"历史周频段 {weekly} 处；收益整体后移 1 交易日" if weekly else "收益整体后移 1 交易日",
    )
    return r, info


def load_multiasset_panel(
    stock_symbols: list[str] | str | None = None,
    fund_codes: list[str] | str | None = None,
    lookback: int = 500,
    benchmark: bool = False,
) -> tuple[pd.DataFrame, list[AssetInfo]]:
    """构造股票/ETF + 场外基金的统一收益面板（已按可用信息日对齐）。"""
    def split(x):
        if x is None:
            return []
        if isinstance(x, str):
            return [s.strip() for s in x.replace("，", ",").split(",") if s.strip()]
        return [str(s).strip() for s in x]

    stocks = split(stock_symbols)
    funds = split(fund_codes)
    if not stocks and not funds:
        store = DuckDBStore()
        df = store.query_df("SELECT symbol FROM portfolio ORDER BY added_date")
        stocks = [str(x) for x in df["symbol"].tolist()] if not df.empty else ["600519", "510300"]
    if benchmark and "sh000001" not in stocks:
        stocks.append("sh000001")

    frames: dict[str, pd.Series] = {}
    infos: list[AssetInfo] = []

    if stocks:
        try:
            panel: ReturnPanel = load_returns(stocks, lookback=lookback)
        except ValueError as e:
            panel = None
            infos.append(AssetInfo(
                symbol=",".join(stocks), kind="stock", source="kline_daily",
                included=False, note=f"本地行情不可用: {str(e)[:80]}",
            ))
        if panel is not None:
            for s in panel.symbols:
                r = panel.returns[s].astype(float)
                kind = classify_symbol(s)
                frames[f"{s}"] = r
                infos.append(AssetInfo(
                    symbol=s, kind=kind, source="kline_daily(close)",
                    start=str(panel.returns.index[0]), end=panel.as_of,
                    observations=int(len(r)),
                    note="场内标的，当日收盘后可得" if kind != "index" else "指数，用于基准对照",
                ))
            for s in panel.dropped:
                infos.append(AssetInfo(
                    symbol=s, kind=classify_symbol(s), source="kline_daily",
                    included=False, note="本地有效样本不足，已排除",
                ))

    for code in funds:
        r, info = _fund_return_series(code, lookback)
        if info.included:
            col = f"OF{str(code).upper().replace('OF', '')}"
            frames[col] = r
            info.symbol = col
            info.note = (info.note + f"；面板列名 {col}").strip("；")
        infos.append(info)

    if not frames:
        raise ValueError("没有任何可用资产数据")

    df = pd.DataFrame(frames).sort_index()
    df.index = [str(d)[:10] for d in df.index]
    df = df.dropna(how="any")
    if len(df) < 60:
        raise ValueError(f"对齐后交易日不足：{len(df)}（基金与股票共同交易日太少）")

    for info in infos:
        if info.included:
            col = info.symbol if info.symbol in df.columns else f"OF{info.symbol.replace('OF', '')}"
            if col in df.columns:
                info.observations = int(df[col].notna().sum())
                info.end = str(df.index[-1])
                if info.start is None:
                    info.start = str(df.index[0])
            else:
                info.included = False
                info.note = "对齐后无共同交易日，已排除"
    return df, infos


# ----------------------------------------------------------------------
# GARCH(1,1) 与分布预测
# ----------------------------------------------------------------------
def fit_garch(r: np.ndarray, alpha: np.ndarray | None = None, beta: np.ndarray | None = None):
    """网格搜索高斯似然的 GARCH(1,1)，仅用 numpy。"""
    x = np.asarray(r, dtype=float)
    x = x - x.mean()
    n = len(x)
    var0 = max(float(x.var()), 1e-12)
    if alpha is None:
        alpha = np.arange(0.02, 0.21, 0.02)
    if beta is None:
        beta = np.arange(0.80, 0.98, 0.01)
    best = (-np.inf, 0.05, 0.90, np.full(n, var0))

    for a in alpha:
        for b in beta:
            if a + b >= 0.999:
                continue
            omega = var0 * (1.0 - a - b)
            var = np.empty(n, dtype=float)
            var[0] = var0
            ok = True
            for t in range(1, n):
                v = omega + a * x[t - 1] ** 2 + b * var[t - 1]
                if not np.isfinite(v) or v <= 0:
                    ok = False
                    break
                var[t] = v
            if not ok:
                continue
            ll = -0.5 * float(np.sum(np.log(var) + x**2 / var))
            if ll > best[0]:
                best = (ll, float(a), float(b), var)
    return {"alpha": best[1], "beta": best[2], "variance": best[3], "loglikelihood": best[0]}


def ewma_variance(r: np.ndarray, half_life: int = 60) -> np.ndarray:
    w = ewma_weights(len(r), half_life)
    x = np.asarray(r, dtype=float)
    mu = float(w @ x)
    var = (x - mu) ** 2
    out = np.empty_like(var)
    out[0] = var[0]
    for t in range(1, len(var)):
        out[t] = (1.0 - 0.5 ** (1.0 / half_life)) * var[t] + 0.5 ** (1.0 / half_life) * out[t - 1]
    return out


class MultiAssetForecaster:
    """在给定收益面板上做多资产统计预测与 walk-forward 验证。"""

    def __init__(
        self,
        returns: pd.DataFrame,
        infos: list[AssetInfo] | None = None,
        mu_shrink: float = 0.30,
        half_life: int = 60,
        lookback: int = 250,
        seed: int = 42,
    ) -> None:
        self.r = returns.astype(float)
        self.symbols = list(self.r.columns)
        self.infos = infos or []
        self.mu_shrink = float(mu_shrink)
        self.half_life = int(half_life)
        self.lookback = int(lookback)
        self.seed = int(seed)

    def _fit(self, window: np.ndarray):
        """返回 (mu_daily, sigma_daily, standardized_residuals, params)。"""
        x = np.asarray(window, dtype=float)
        w = ewma_weights(len(x), self.half_life)
        mu_raw = float(w @ x)
        mu = self.mu_shrink * mu_raw

        g = fit_garch(x)
        var = g["variance"]
        sigma = float(np.sqrt(max(var[-1], 1e-12)))
        resid = (x - mu_raw) / np.sqrt(np.maximum(var, 1e-12))
        resid = resid[np.isfinite(resid)]
        if resid.size < 30:
            resid = (x - x.mean()) / max(float(x.std()), 1e-12)
        params = {
            "garch_alpha": g["alpha"], "garch_beta": g["beta"],
            "garch_persistence": g["alpha"] + g["beta"],
            "ewma_mu": mu_raw, "shrunk_mu": mu,
        }
        return mu, sigma, resid, params

    def predict(
        self,
        symbol: str,
        horizon: int = 20,
        n_sim: int = 5000,
        calibration: dict[int, dict[float, float]] | None = None,
    ) -> tuple[ForecastResult, dict]:
        h = int(horizon)
        window = self.r[symbol].iloc[-self.lookback :].to_numpy(dtype=float)
        mu, sigma, resid, params = self._fit(window)
        cal = (calibration or {}).get(h, {})
        scale = float(cal.get("interval_scale", 1.0))
        rng = np.random.default_rng(self.seed + h)
        draws = rng.choice(resid, size=int(n_sim), replace=True)
        sims = mu * h + sigma * scale * np.sqrt(h) * draws

        p_raw = float((sims > 0).mean())
        p_cal = self._calibrate(p_raw, cal.get("prob", {}))

        res = ForecastResult(
            symbol=symbol, horizon=h,
            mu=float(mu * h), vol=float(sigma * np.sqrt(h)),
            var95=float(max(-np.quantile(sims, 0.05), 0.0)),
            cvar95=float(max(-sims[sims <= np.quantile(sims, 0.05)].mean(), 0.0)),
            q05=float(np.quantile(sims, 0.05)), q50=float(np.quantile(sims, 0.50)),
            q95=float(np.quantile(sims, 0.95)),
            prob_up_raw=p_raw, prob_up_calibrated=p_cal,
        )
        return res, params

    @staticmethod
    def _calibrate(p: float, mapping: dict[float, float]) -> float:
        if not mapping:
            return p
        keys = np.array(sorted(mapping))
        bucket = float(keys[np.argmin(np.abs(keys - p))])
        return float(mapping[bucket])

    def validate(
        self,
        horizons: tuple[int, ...] = (1, 5, 20, 60),
        step: int | None = None,
    ) -> dict[int, ValidationResult]:
        """Walk-forward 验证 + 分桶校准曲线。"""
        out: dict[int, ValidationResult] = {}
        n = len(self.r)
        for h in horizons:
            st = step or max(h, 5)
            recs: list[tuple[float, bool, bool, float]] = []
            for t in range(self.lookback, n - h, st):
                for s in self.symbols:
                    window = self.r[s].iloc[t - self.lookback : t].to_numpy(dtype=float)
                    mu, sigma, resid, _ = self._fit(window)
                    rng = np.random.default_rng(self.seed + t + h)
                    draws = rng.choice(resid, size=400, replace=True)
                    sims = mu * h + sigma * np.sqrt(h) * draws
                    q05, q95 = float(np.quantile(sims, 0.05)), float(np.quantile(sims, 0.95))
                    p = float((sims > 0).mean())
                    actual = float(self.r[s].iloc[t : t + h].sum())
                    realized_vol = float(self.r[s].iloc[t : t + h].std(ddof=1) * np.sqrt(max(h, 2)))
                    recs.append({
                        "p": p, "hit": actual > 0, "covered": q05 <= actual <= q95,
                        "volerr": abs(sigma * np.sqrt(h) - realized_vol),
                        "mu": mu * h, "sigma": sigma * np.sqrt(h), "actual": actual,
                    })

            if not recs:
                continue
            ps = np.array([x["p"] for x in recs])
            hits = np.array([float(x["hit"]) for x in recs])
            cov = np.array([float(x["covered"]) for x in recs])
            volerr = np.array([x["volerr"] for x in recs])

            # 区间覆盖校准：找一个缩放系数，使 |实际收益-预测均值| <= 1.96*s*预测波动
            # 的经验覆盖率最接近 95%。避免把 95% 区间报成实际只有 67% 的覆盖率。
            centers = np.array([x["mu"] for x in recs])
            sigmas = np.array([x["sigma"] for x in recs])
            actuals = np.array([x["actual"] for x in recs])
            best_s, best_gap = 1.0, np.inf
            for s in np.linspace(1.0, 3.0, 41):
                c = float((np.abs(actuals - centers) <= 1.96 * s * sigmas).mean())
                gap = abs(c - 0.95)
                if gap < best_gap:
                    best_s, best_gap = float(s), gap

            curve = []
            edges = np.linspace(0.0, 1.0, 11)
            mapping: dict[float, float] = {}
            for lo, hi in zip(edges[:-1], edges[1:]):
                mask = (ps >= lo) & (ps < hi if hi < 1 else ps <= hi)
                if mask.any():
                    center = float((lo + hi) / 2)
                    rate = float(hits[mask].mean())
                    mapping[center] = rate
                    curve.append({"bucket": center, "mean_raw_prob": float(ps[mask].mean()),
                                  "actual_rate": rate, "count": int(mask.sum())})

            out[h] = ValidationResult(
                horizon=h,
                direction_hit_rate=float(hits.mean()),
                brier_score=float(np.mean((ps - hits) ** 2)),
                coverage_95=float(cov.mean()),
                vol_mae=float(volerr.mean()),
                n_predictions=len(recs),
                interval_scale=best_s,
                calibration_curve=curve,
            )
            out[h]._calibration_map = {  # type: ignore[attr-defined]
                "prob": mapping, "interval_scale": best_s,
            }
        return out

    def portfolio_forecast(
        self,
        weights: dict[str, float],
        horizon: int = 20,
        n_sim: int = 10000,
        validation: dict[int, ValidationResult] | None = None,
    ) -> tuple[dict, pd.DataFrame]:
        """组合层预测：用预测波动 + 相关矩阵 + filtered historical simulation。"""
        w = pd.Series(0.0, index=self.symbols, dtype=float)
        for k, v in weights.items():
            if k in w.index:
                w[k] = float(v)
        if w.sum() <= 0:
            raise ValueError("权重为空")
        w = w / w.sum()

        mus, sigmas, params = [], [], {}
        for s in self.symbols:
            window = self.r[s].iloc[-self.lookback :].to_numpy(dtype=float)
            mu, sigma, _, p = self._fit(window)
            mus.append(mu)
            sigmas.append(sigma)
            params[s] = p

        corr = self.r.corr()
        vol = pd.Series(sigmas, index=self.symbols)
        cov = corr.mul(np.outer(vol.to_numpy(), vol.to_numpy()), axis=0)
        cov.index, cov.columns = self.symbols, self.symbols

        h = int(horizon)
        mu_p = float(w @ pd.Series(mus, index=self.symbols) * h)
        vol_p = float(np.sqrt(w.to_numpy() @ cov.to_numpy() @ w.to_numpy()) * np.sqrt(h))

        rng = np.random.default_rng(self.seed + 999)
        residual_draws = {}
        for s in self.symbols:
            window = self.r[s].iloc[-self.lookback :].to_numpy(dtype=float)
            _, _, resid, _ = self._fit(window)
            residual_draws[s] = rng.choice(resid, size=n_sim, replace=True)
        sims = np.zeros(n_sim, dtype=float)
        for s in self.symbols:
            j = self.symbols.index(s)
            sims += float(w[s]) * (mus[j] * h + float(vol.iloc[j]) * np.sqrt(h) * residual_draws[s])

        q = np.quantile(sims, [0.05, 0.5, 0.95])
        result = {
            "horizon": h,
            "expected_return": mu_p,
            "volatility": vol_p,
            "var95": float(max(-q[0], 0.0)),
            "cvar95": float(max(-sims[sims <= q[0]].mean(), 0.0)),
            "q05": float(q[0]), "q50": float(q[1]), "q95": float(q[2]),
            "prob_up_raw": float((sims > 0).mean()),
            "weights": {k: float(v) for k, v in w.items() if v > 1e-6},
        }
        return result, cov
