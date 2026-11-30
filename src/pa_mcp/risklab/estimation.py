"""步骤 2.2 / 2.3：预期收益与协方差矩阵估计。

全部为闭式解或简单迭代，仅依赖 numpy / pandas。
公式来源见 docs/risk-model/02-model-design.md 与 01-research.md。
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252

CovMethod = Literal["sample", "ewma", "ledoit_wolf", "oas"]
MuMethod = Literal["hist", "ewma"]


def ewma_weights(n: int, half_life: float) -> np.ndarray:
    """指数衰减权重，最近一日权重最大，总和为 1。"""
    if half_life <= 0:
        raise ValueError("half_life 必须为正数")
    lam = float(0.5 ** (1.0 / half_life))
    w = lam ** np.arange(n - 1, -1, -1, dtype=float)
    return w / w.sum()


def expected_returns(
    returns: pd.DataFrame,
    method: MuMethod = "hist",
    half_life: float = 60.0,
    annualize: bool = True,
) -> tuple[pd.Series, pd.Series]:
    """估计日/年化预期收益与估计标准误。

    返回:
        mu: DataFrame 各列的平均收益（年化 = ×252）
        stderr: 同样的标准误（年化 = ×sqrt(252) 后 ×252? 这里给出日频 SE×252）
    """
    x = returns.to_numpy(dtype=float)
    n = x.shape[0]
    if n < 2:
        raise ValueError("样本数不足")

    if method == "hist":
        mu = x.mean(axis=0)
    elif method == "ewma":
        mu = ewma_weights(n, half_life) @ x
    else:
        raise ValueError(f"未知 mu_method: {method}")

    sd = x.std(axis=0, ddof=1)
    eff_n = n if method == "hist" else max(2.0, 2.0 * half_life)
    stderr = sd / np.sqrt(eff_n)

    factor = TRADING_DAYS_PER_YEAR if annualize else 1.0
    se_factor = TRADING_DAYS_PER_YEAR if annualize else 1.0
    return (
        pd.Series(mu * factor, index=returns.columns, name="mu"),
        pd.Series(stderr * se_factor, index=returns.columns, name="stderr"),
    )


def _sample_cov(x: np.ndarray) -> np.ndarray:
    """样本协方差，分母用 n（与 LW/OAS 公式保持一致）。"""
    xc = x - x.mean(axis=0)
    return xc.T @ xc / x.shape[0]


def covariance(
    returns: pd.DataFrame,
    method: CovMethod = "ledoit_wolf",
    half_life: float = 60.0,
    annualize: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """估计协方差矩阵。

    Args:
        returns: T×N 日收益 DataFrame
        method: sample / ewma / ledoit_wolf / oas
        half_life: ewma 半衰期（交易日）

    Returns:
        cov: N×N DataFrame（日频或年化）
        info: 收缩强度、条件数、有效样本等诊断信息
    """
    x = returns.to_numpy(dtype=float)
    n, p = x.shape
    if n < 2 or p < 2:
        raise ValueError("协方差估计至少需要 2 个样本和 2 个资产")

    shrink: float | None = None
    if method == "sample":
        cov = _sample_cov(x)
    elif method == "ewma":
        w = ewma_weights(n, half_life)
        xc = x - (w @ x)
        cov = (xc * w[:, None]).T @ xc
        cov = 0.5 * (cov + cov.T)
    elif method == "ledoit_wolf":
        # Ledoit & Wolf (2004)：向 mu_I * I 收缩，强度 delta 由数据解析求出。
        # 与 scikit-learn covariance/_shrunk_covariance.py:ledoit_wolf_shrinkage 一致。
        xc = x - x.mean(axis=0)
        x2 = xc**2
        emp_trace = x2.sum(axis=0) / n  # diag(S) with divisor n
        mu_i = float(emp_trace.sum()) / p
        beta_term = float((x2.T @ x2).sum())
        delta_term = float(((xc.T @ xc) ** 2).sum()) / (n**2)
        beta = (1.0 / (p * n)) * (beta_term / n - delta_term)
        delta_num = delta_term - 2.0 * mu_i * float(emp_trace.sum()) + p * mu_i**2
        delta_num /= p
        beta = min(beta, delta_num)
        shrink = 0.0 if delta_num <= 0 or beta <= 0 else float(np.clip(beta / delta_num, 0.0, 1.0))
        s = _sample_cov(x)
        cov = (1.0 - shrink) * s + shrink * mu_i * np.eye(p)
    elif method == "oas":
        # Chen, Wiesel, Eldar & Hero (2010) Eq.23，目标同为 mu_I * I。
        s = _sample_cov(x)
        a = float(np.mean(s**2))
        mu_i = float(np.trace(s)) / p
        b = mu_i**2
        den = (n + 1.0) * (a - b / p)
        shrink = 1.0 if den <= 0 else float(np.clip((a + b) / den, 0.0, 1.0))
        cov = (1.0 - shrink) * s + shrink * mu_i * np.eye(p)
    else:
        raise ValueError(f"未知 cov_method: {method}")

    cov = 0.5 * (cov + cov.T)
    eig = np.linalg.eigvalsh(cov)
    info = {
        "method": method,
        "observations": int(n),
        "assets": int(p),
        "shrinkage": shrink,
        "min_eigenvalue": float(eig.min()) if len(eig) else None,
        "condition_number": float(eig.max() / eig.min()) if eig.min() > 0 else None,
        "half_life": half_life if method == "ewma" else None,
    }

    factor = TRADING_DAYS_PER_YEAR if annualize else 1.0
    out = pd.DataFrame(cov * factor, index=returns.columns, columns=returns.columns)
    return out, info


def correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """收益相关矩阵（Pearson）。"""
    x = returns.to_numpy(dtype=float)
    sd = x.std(axis=0, ddof=1)
    if np.any(sd <= 0):
        raise ValueError("存在零波动标的，无法计算相关矩阵")
    c = np.corrcoef(x, rowvar=False)
    return pd.DataFrame(c, index=returns.columns, columns=returns.columns)


def covariance_from_correlation(corr: pd.DataFrame, vol: pd.Series) -> pd.DataFrame:
    """由相关矩阵和年化波动率重构年化协方差。HRP 聚类中会用到。"""
    v = vol.to_numpy()
    cov = corr.to_numpy() * np.outer(v, v)
    return pd.DataFrame(cov, index=corr.index, columns=corr.columns)


def annualize_vol(daily_cov: pd.DataFrame) -> pd.Series:
    """从日频协方差提取年化波动率。"""
    return pd.Series(
        np.sqrt(np.maximum(np.diag(daily_cov.to_numpy()), 0.0) * TRADING_DAYS_PER_YEAR),
        index=daily_cov.index,
        name="vol_ann",
    )
