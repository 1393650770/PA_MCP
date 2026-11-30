"""步骤 2.4 / 2.5：风险度量与风险贡献分解。

所有函数都返回 float 或 DataFrame，可直接 JSON 序列化（调用方转 float）。
损失以正数表示：VaR=0.03 表示 95% 置信下未来 1 日最多亏 3%。
"""

from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252
_Z95 = NormalDist().inv_cdf(0.95)
_Z99 = NormalDist().inv_cdf(0.99)


def z_score(alpha: float) -> float:
    """alpha 置信度对应的标准正态分位数（负值，如 0.95 -> -1.645）。"""
    if not 0.5 < alpha < 1.0:
        raise ValueError("alpha 必须在 (0.5, 1) 之间")
    return NormalDist().inv_cdf(1.0 - alpha)


def portfolio_returns(returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """组合日收益序列。weights 的 index 与 returns.columns 对齐。"""
    w = weights.reindex(returns.columns).fillna(0.0).astype(float)
    return returns.mul(w, axis=1).sum(axis=1)


def expected_return(weights: pd.Series, mu_ann: pd.Series) -> float:
    return float(weights.reindex(mu_ann.index).fillna(0.0) @ mu_ann)


def annual_volatility(weights: pd.Series, cov_ann: pd.DataFrame) -> float:
    w = weights.reindex(cov_ann.index).fillna(0.0).to_numpy(dtype=float)
    c = cov_ann.reindex(index=weights.index, columns=weights.index).to_numpy(dtype=float)
    return float(np.sqrt(max(float(w @ c @ w), 0.0)))


def var_historical(rp: pd.Series, alpha: float = 0.95) -> float:
    q = float(np.quantile(rp.to_numpy(dtype=float), 1.0 - alpha))
    return float(max(-q, 0.0))


def cvar_historical(rp: pd.Series, alpha: float = 0.95) -> float:
    q = float(np.quantile(rp.to_numpy(dtype=float), 1.0 - alpha))
    tail = rp.to_numpy(dtype=float)
    tail = tail[tail <= q]
    return float(max(-tail.mean(), 0.0)) if tail.size else var_historical(rp, alpha)


def var_parametric(
    mu_daily: float, sigma_daily: float, alpha: float = 0.95
) -> float:
    z = z_score(alpha)
    return float(max(-(mu_daily + z * sigma_daily), 0.0))


def var_cornish_fisher(
    rp: pd.Series,
    mu_daily: float,
    sigma_daily: float,
    alpha: float = 0.95,
) -> float:
    """Cornish-Fisher 修正 VaR，捕捉偏度与超额峰度（A 股肥尾）。"""
    z = z_score(alpha)
    x = rp.to_numpy(dtype=float)
    n = len(x)
    if n < 4 or sigma_daily <= 0:
        return var_parametric(mu_daily, sigma_daily, alpha)
    m2 = float(np.mean((x - x.mean()) ** 2))
    m3 = float(np.mean((x - x.mean()) ** 3))
    m4 = float(np.mean((x - x.mean()) ** 4))
    skew = m3 / (m2**1.5) if m2 > 0 else 0.0
    kurt = m4 / (m2**2) - 3.0 if m2 > 0 else 0.0
    zc = (
        z
        + (z**2 - 1.0) * skew / 6.0
        + (z**3 - 3.0 * z) * kurt / 24.0
        - (2.0 * z**3 - 5.0 * z) * skew**2 / 36.0
    )
    return float(max(-(mu_daily + zc * sigma_daily), 0.0))


def max_drawdown(rp: pd.Series) -> tuple[float, pd.Series, pd.Series]:
    """返回 (最大回撤正数, NAV 序列, 回撤序列（负数）)。"""
    nav = (1.0 + rp).cumprod()
    peak = nav.cummax()
    dd = nav / peak - 1.0
    return float(max(-dd.min(), 0.0)), nav, dd


def sharpe_ratio(mu_ann: float, vol_ann: float, rf_ann: float) -> float:
    if vol_ann <= 0:
        return 0.0
    return float((mu_ann - rf_ann) / vol_ann)


def sortino_ratio(rp: pd.Series, mu_ann: float, rf_ann: float) -> float:
    target = rf_ann / TRADING_DAYS_PER_YEAR
    downside = np.minimum(rp.to_numpy(dtype=float) - target, 0.0)
    dd = float(np.sqrt(np.mean(downside**2)))
    if dd <= 0:
        return 0.0
    return float((mu_ann - rf_ann) / (dd * np.sqrt(TRADING_DAYS_PER_YEAR)))


def concentration(weights: pd.Series) -> dict[str, float]:
    w = weights[weights > 0].astype(float)
    total = float(w.sum())
    if total <= 0:
        return {"hhi": 0.0, "effective_n": 0.0, "top1_weight": 0.0, "top3_weight": 0.0}
    p = w / total
    hhi = float((p**2).sum())
    return {
        "hhi": hhi,
        "effective_n": 1.0 / hhi if hhi > 0 else 0.0,
        "top1_weight": float(p.max()),
        "top3_weight": float(p.nlargest(3).sum()),
    }


def diversification_ratio(weights: pd.Series, cov_ann: pd.DataFrame) -> float:
    """加权平均单资产波动 / 组合波动；>=1，越大分散效果越好。"""
    w = weights.reindex(cov_ann.index).fillna(0.0).astype(float)
    vols = pd.Series(np.sqrt(np.maximum(np.diag(cov_ann.to_numpy()), 0.0)), index=cov_ann.index)
    pv = annual_volatility(weights, cov_ann)
    if pv <= 0:
        return 1.0
    return float((w * vols).sum() / pv)


def risk_contributions(weights: pd.Series, cov_ann: pd.DataFrame) -> pd.DataFrame:
    """欧拉风险贡献分解。返回列：marginal / component_vol / pct。"""
    w = weights.reindex(cov_ann.index).fillna(0.0).astype(float)
    c = cov_ann.reindex(index=w.index, columns=w.index).to_numpy(dtype=float)
    v = float(np.sqrt(max(w.to_numpy() @ c @ w.to_numpy(), 0.0)))
    mrc = c @ w.to_numpy()
    if v <= 0:
        return pd.DataFrame(
            {"marginal": np.zeros(len(w)), "component_vol": np.zeros(len(w)), "pct": np.zeros(len(w))},
            index=w.index,
        )
    comp = w.to_numpy() * mrc / v
    pct = comp / v
    return pd.DataFrame(
        {"marginal": mrc, "component_vol": comp, "pct": pct}, index=w.index
    )


def beta_tracking(rp: pd.Series, benchmark: pd.Series | None) -> dict[str, float]:
    if benchmark is None:
        return {"beta": None, "tracking_error": None, "corr_benchmark": None}
    b = benchmark.reindex(rp.index).dropna()
    aligned = rp.reindex(b.index)
    var_b = float(b.var(ddof=1))
    if var_b <= 0:
        return {"beta": None, "tracking_error": None, "corr_benchmark": None}
    beta = float(aligned.cov(b) / var_b)
    te = float((aligned - b).std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
    corr = float(aligned.corr(b))
    return {
        "beta": beta,
        "tracking_error": te,
        "corr_benchmark": corr,
    }
