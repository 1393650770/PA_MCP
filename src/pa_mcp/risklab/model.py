"""步骤 2.4 ~ 2.10：组合风险预测主模型。

设计原则：
- 输入是 ReturnPanel（或任意 T×N 日收益 DataFrame），不在这里碰 IO。
- 所有优化都是 long-only + 权重上限的投影迭代，不依赖 scipy / cvxpy。
- 所有输出都带 as_of / 估计口径，避免把历史统计说成今日预测。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Literal, Mapping

import numpy as np
import pandas as pd

from .data import ReturnPanel, from_returns_frame, sector_map
from .estimation import (
    TRADING_DAYS_PER_YEAR,
    correlation_matrix,
    covariance,
    expected_returns,
)
from .measures import (
    annual_volatility,
    beta_tracking,
    cvar_historical,
    concentration,
    diversification_ratio,
    expected_return,
    max_drawdown,
    portfolio_returns,
    risk_contributions,
    sharpe_ratio,
    sortino_ratio,
    var_cornish_fisher,
    var_historical,
    var_parametric,
    z_score,
)

Objective = Literal["equal_weight", "min_variance", "max_sharpe", "risk_parity", "hrp"]


@dataclass
class RiskReport:
    name: str
    weights: pd.Series
    metrics: dict
    contributions: pd.DataFrame
    sector_contributions: pd.DataFrame
    returns: pd.Series
    nav: pd.Series
    drawdown: pd.Series

    def to_dict(self, include_series: bool = False) -> dict:
        out = {
            "name": self.name,
            "weights": {k: float(v) for k, v in self.weights.items() if v > 1e-6},
            "metrics": self.metrics,
            "contributions": {
                k: {c: float(v) for c, v in row.items()}
                for k, row in self.contributions.iterrows()
            },
            "sector_contributions": {
                k: float(v) for k, v in self.sector_contributions["pct"].items()
            },
        }
        if include_series:
            out["returns"] = {str(k): float(v) for k, v in self.returns.items()}
            out["nav"] = {str(k): float(v) for k, v in self.nav.items()}
            out["drawdown"] = {str(k): float(v) for k, v in self.drawdown.items()}
        return out


@dataclass
class OptimizationResult:
    objective: str
    weights: pd.Series
    diagnostics: dict = field(default_factory=dict)


class PortfolioRiskModel:
    """组合风险预测模型。

    Args:
        panel: 收益面板（本地库或外部提供）
        cov_method: sample / ewma / ledoit_wolf / oas
        mu_method: hist / ewma
        half_life: ewma 半衰期
        rf_ann: 年化无风险利率
        benchmark: 基准日收益序列（可选，如 sh000001）
        sectors: symbol -> 行业（可选，默认从 stock_basic 读取）
        seed: 蒙特卡洛随机种子
    """

    def __init__(
        self,
        panel: ReturnPanel | pd.DataFrame,
        cov_method: str = "ledoit_wolf",
        mu_method: str = "hist",
        half_life: float = 60.0,
        rf_ann: float = 0.02,
        benchmark: pd.Series | None = None,
        sectors: Mapping[str, str] | None = None,
        seed: int = 42,
    ) -> None:
        self.panel = panel if isinstance(panel, ReturnPanel) else from_returns_frame(panel)
        self.r = self.panel.returns
        self.assets = list(self.r.columns)
        self.as_of = self.panel.as_of
        self.seed = int(seed)
        self.rf_ann = float(rf_ann)

        self.mu_daily, self.mu_stderr = expected_returns(
            self.r, method=mu_method, half_life=half_life, annualize=False
        )
        self.cov_daily, self.cov_info = covariance(
            self.r, method=cov_method, half_life=half_life, annualize=False
        )
        self.mu_ann = self.mu_daily * TRADING_DAYS_PER_YEAR
        self.cov_ann = self.cov_daily * TRADING_DAYS_PER_YEAR
        self.corr = correlation_matrix(self.r)
        self.sectors = dict(sectors) if sectors else sector_map(self.assets)
        self.benchmark = benchmark.reindex(self.r.index) if benchmark is not None else None
        self._rng = np.random.default_rng(self.seed)

    # ------------------------------------------------------------------
    # 基础工具
    # ------------------------------------------------------------------
    def normalize_weights(
        self,
        weights: Mapping[str, float] | pd.Series,
        max_weight: float = 1.0,
    ) -> pd.Series:
        """权重对齐到资产列表：缺失补 0、负值截断、上限截断、重新归一化。"""
        w = pd.Series(0.0, index=self.assets, dtype=float)
        for k, v in dict(weights).items():
            if k in w.index and np.isfinite(v):
                w[k] = float(v)
        w = w.clip(lower=0.0, upper=max_weight)
        s = float(w.sum())
        if s <= 0:
            raise ValueError("权重必须至少有一个正数")
        return w / s

    @staticmethod
    def _project_simplex_box(v: np.ndarray, cap: float) -> np.ndarray:
        """投影到 {0<=w<=cap, sum(w)=1}，二分求拉格朗日乘子。"""
        v = np.asarray(v, dtype=float)
        lo, hi = float(v.min() - 1.0), float(v.max() + 1.0)
        for _ in range(80):
            mid = (lo + hi) / 2.0
            s = np.clip(v - mid, 0.0, cap).sum()
            if s > 1.0:
                lo = mid
            else:
                hi = mid
        return np.clip(v - (lo + hi) / 2.0, 0.0, cap)

    # ------------------------------------------------------------------
    # 2.4 / 2.5：给定持仓的风险分析
    # ------------------------------------------------------------------
    def analyze(
        self,
        weights: Mapping[str, float] | pd.Series,
        name: str = "portfolio",
        max_weight: float = 1.0,
    ) -> RiskReport:
        w = self.normalize_weights(weights, max_weight=max_weight)
        rp = portfolio_returns(self.r, w)
        mu_ann = expected_return(w, self.mu_ann)
        vol_ann = annual_volatility(w, self.cov_ann)
        mdd, nav, dd = max_drawdown(rp)

        rp_daily_mu = float(rp.mean())
        rp_daily_sigma = float(rp.std(ddof=1))
        var95 = var_historical(rp, 0.95)
        var99 = var_historical(rp, 0.99)
        cvar95 = cvar_historical(rp, 0.95)
        cvar99 = cvar_historical(rp, 0.99)

        conc = concentration(w)
        bm = beta_tracking(rp, self.benchmark)
        contrib = risk_contributions(w, self.cov_ann)

        sec_keys = [self.sectors.get(s, "未分类") for s in contrib.index]
        sec = contrib["pct"].groupby(sec_keys).sum().to_frame("pct")
        sec = sec.sort_values("pct", ascending=False)

        metrics = {
            "as_of": self.as_of,
            "observations": int(len(rp)),
            "n_holdings": int((w > 1e-6).sum()),
            "expected_return_ann": mu_ann,
            "volatility_ann": vol_ann,
            "sharpe": sharpe_ratio(mu_ann, vol_ann, self.rf_ann),
            "sortino": sortino_ratio(rp, mu_ann, self.rf_ann),
            "max_drawdown": mdd,
            "calmar": float(mu_ann / mdd) if mdd > 0 else None,
            "var_95_hist": var95,
            "var_99_hist": var99,
            "var_95_param": var_parametric(rp_daily_mu, rp_daily_sigma, 0.95),
            "var_95_cornish_fisher": var_cornish_fisher(rp, rp_daily_mu, rp_daily_sigma, 0.95),
            "cvar_95": cvar95,
            "cvar_99": cvar99,
            "hhi": conc["hhi"],
            "effective_n": conc["effective_n"],
            "top1_weight": conc["top1_weight"],
            "top3_weight": conc["top3_weight"],
            "diversification_ratio": diversification_ratio(w, self.cov_ann),
            "beta": bm["beta"],
            "tracking_error": bm["tracking_error"],
            "corr_benchmark": bm["corr_benchmark"],
            "mu_est_stderr_ann": float(
                (w * self.mu_stderr * TRADING_DAYS_PER_YEAR).abs().sum()
            ),
            "cov_method": str(self.cov_info["method"]),
            "cov_shrinkage": self.cov_info["shrinkage"],
        }
        return RiskReport(
            name=name,
            weights=w,
            metrics=metrics,
            contributions=contrib,
            sector_contributions=sec,
            returns=rp,
            nav=nav,
            drawdown=dd,
        )

    def compare(
        self, portfolios: Mapping[str, Mapping[str, float]], max_weight: float = 1.0
    ) -> tuple[pd.DataFrame, dict[str, RiskReport]]:
        """多组合对比：同一份 mu/Sigma/历史序列上评估，保证可比。"""
        rows: list[dict] = []
        reports: dict[str, RiskReport] = {}
        for name, w in portfolios.items():
            rep = self.analyze(w, name=str(name), max_weight=max_weight)
            reports[str(name)] = rep
            row = {"组合": str(name)}
            row.update(rep.metrics)
            row["风险贡献Top1"] = (
                rep.contributions["pct"].idxmax() if not rep.contributions.empty else None
            )
            rows.append(row)
        return pd.DataFrame(rows).set_index("组合"), reports

    # ------------------------------------------------------------------
    # 2.6：权重优化
    # ------------------------------------------------------------------
    def _quadratic_min(self, linear: np.ndarray, cap: float, iters: int = 400) -> np.ndarray:
        """min -linear·w + w'Cw, w in C。投影梯度。"""
        c = self.cov_ann.to_numpy(dtype=float)
        lipschitz = max(float(np.linalg.eigvalsh(c).max()), 1e-12)
        eta = 1.0 / (2.0 * lipschitz)
        w = self._project_simplex_box(np.ones(len(c)) / len(c), cap)
        for _ in range(iters):
            grad = -linear + 2.0 * c @ w
            nw = self._project_simplex_box(w - eta * grad, cap)
            if np.max(np.abs(nw - w)) < 1e-10:
                w = nw
                break
            w = nw
        return w

    def _hrp_weights(self, cap: float) -> pd.Series:
        """层次风险平价：相关距离 + 平均联动聚类 + 序列二分。"""
        n = len(self.assets)
        corr = self.corr.to_numpy(dtype=float)
        dist = np.sqrt(np.clip((1.0 - corr) / 2.0, 0.0, None))
        np.fill_diagonal(dist, np.inf)
        clusters: list = [i for i in range(n)]  # 叶子为 int，内部节点为二元组

        def flat(node) -> list[int]:
            if isinstance(node, int):
                return [node]
            return flat(node[0]) + flat(node[1])

        def avg_dist(a, b) -> float:
            ia, ib = flat(a), flat(b)
            return float(dist[np.ix_(ia, ib)].mean())

        while len(clusters) > 1:
            best = (np.inf, 0, 1)
            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    d = avg_dist(clusters[i], clusters[j])
                    if d < best[0]:
                        best = (d, i, j)
            _, i, j = best
            merged = (clusters[i], clusters[j])
            clusters = [c for k, c in enumerate(clusters) if k not in (i, j)] + [merged]
        tree = clusters[0]

        cov = self.cov_ann.to_numpy(dtype=float)

        def var_of(node) -> float:
            idx = flat(node)
            sub = cov[np.ix_(idx, idx)]
            w = np.ones(len(idx)) / len(idx)
            return max(float(w @ sub @ w), 1e-12)

        def allocate(node) -> dict[int, float]:
            if isinstance(node, int):
                return {node: 1.0}
            left, right = node
            ivl, ivr = 1.0 / var_of(left), 1.0 / var_of(right)
            a = ivl / (ivl + ivr)
            out: dict[int, float] = {}
            for k, v in allocate(left).items():
                out[k] = out.get(k, 0.0) + v * a
            for k, v in allocate(right).items():
                out[k] = out.get(k, 0.0) + v * (1.0 - a)
            return out

        raw = allocate(tree)
        v = np.array([raw.get(i, 0.0) for i in range(n)])
        proj = self._project_simplex_box(v, cap)
        return pd.Series(proj, index=self.assets, name="hrp")

    def optimize(
        self,
        objective: Objective = "min_variance",
        max_weight: float = 0.4,
        iters: int = 400,
    ) -> OptimizationResult:
        """求 long-only / 权重上限约束下的权重。

        objective: equal_weight / min_variance / max_sharpe / risk_parity / hrp
        """
        n = len(self.assets)
        cap = float(np.clip(max_weight, 1.0 / n, 1.0))
        mu = self.mu_ann.to_numpy(dtype=float)
        c = self.cov_ann.to_numpy(dtype=float)

        if objective == "equal_weight":
            w = self._project_simplex_box(np.ones(n) / n, cap)
            return OptimizationResult(objective, pd.Series(w, index=self.assets, name=objective))

        if objective == "min_variance":
            w = self._quadratic_min(np.zeros(n), cap, iters=iters)
            return OptimizationResult(
                objective,
                pd.Series(w, index=self.assets, name=objective),
                {"iterations": iters, "max_weight": cap},
            )

        if objective == "max_sharpe":
            # 对 lambda 扫描 mean-variance utility，再取 Sharpe 最大者。
            best: tuple[float, np.ndarray] | None = None
            for lam in np.geomspace(0.05, 50.0, 40):
                # 对固定 lam 解 max mu·w - lam·w'Cw（投影梯度）。
                lipschitz = max(float(np.linalg.eigvalsh(c).max()), 1e-12)
                eta = 1.0 / (2.0 * lam * lipschitz)
                w = self._project_simplex_box(np.ones(n) / n, cap)
                for _ in range(200):
                    nw = self._project_simplex_box(
                        w + eta * (mu - 2.0 * lam * c @ w), cap
                    )
                    if np.max(np.abs(nw - w)) < 1e-10:
                        w = nw
                        break
                    w = nw
                vol = float(np.sqrt(max(w @ c @ w, 1e-16)))
                sharpe = (float(w @ mu) - self.rf_ann) / vol
                if best is None or sharpe > best[0]:
                    best = (sharpe, w)
            assert best is not None
            return OptimizationResult(
                objective,
                pd.Series(best[1], index=self.assets, name=objective),
                {"sharpe": best[0], "lambda_grid": [0.05, 50.0], "max_weight": cap},
            )

        if objective == "risk_parity":
            # 乘法迭代：RC_i 高于目标则减仓，低于目标则加仓。
            w = self._project_simplex_box(np.ones(n) / n, cap)
            for _ in range(2000):
                denom = max(float(w @ c @ w), 1e-16)
                mrc = c @ w
                rc = w * mrc / denom
                target = np.ones(n) / n
                factor = np.clip(target / np.maximum(rc, 1e-12), 0.5, 2.0) ** 0.5
                nw = self._project_simplex_box(w * factor, cap)
                if np.max(np.abs(nw - w)) < 1e-11:
                    w = nw
                    break
                w = nw
            return OptimizationResult(
                objective,
                pd.Series(w, index=self.assets, name=objective),
                {"iterations": 2000, "max_weight": cap},
            )

        if objective == "hrp":
            w = self._hrp_weights(cap)
            return OptimizationResult(
                objective, w, {"method": "average-linkage + bisection", "max_weight": cap}
            )

        raise ValueError(f"未知 objective: {objective}")

    # ------------------------------------------------------------------
    # 2.7：有效前沿
    # ------------------------------------------------------------------
    def efficient_frontier(
        self, n_samples: int = 4000, n_points: int = 25, max_weight: float = 1.0
    ) -> dict:
        """解析前沿（允许卖空）+ 长仓随机采样近似前沿。"""
        c = self.cov_ann.to_numpy(dtype=float)
        mu = self.mu_ann.to_numpy(dtype=float)
        n = len(mu)

        # 解析前沿
        inv = np.linalg.pinv(c)
        ones = np.ones(n)
        a = float(ones @ inv @ ones)
        b = float(ones @ inv @ mu)
        cc = float(mu @ inv @ mu)
        d = a * cc - b**2
        analytic = pd.DataFrame(columns=["return", "vol"])
        if d > 1e-12:
            grid = np.linspace(float(mu.min()), float(mu.max()), n_points)
            vol2 = (a * grid**2 - 2.0 * b * grid + cc) / d
            analytic = pd.DataFrame(
                {"return": grid, "vol": np.sqrt(np.maximum(vol2, 0.0))}
            )

        # long-only 采样
        rng = np.random.default_rng(self.seed)
        weights = rng.dirichlet(np.ones(n), size=int(n_samples))
        if max_weight < 1.0:
            weights = np.array(
                [self._project_simplex_box(w, max_weight) for w in weights]
            )
        rets = weights @ mu
        vols = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", weights, c, weights), 0.0))
        cloud = pd.DataFrame({"vol": vols, "return": rets})

        # 按目标收益分箱，取每箱最低波动
        frontier_rows = []
        if n_samples > 0:
            edges = np.linspace(rets.min(), rets.max(), n_points + 1)
            for lo, hi in zip(edges[:-1], edges[1:]):
                mask = (rets >= lo) & (rets < hi if hi < edges[-1] else rets <= hi)
                if mask.any():
                    i = int(np.argmin(np.where(mask, vols, np.inf)))
                    frontier_rows.append({"vol": float(vols[i]), "return": float(rets[i])})
        frontier = pd.DataFrame(frontier_rows)
        if not frontier.empty:
            frontier = frontier.sort_values("vol").reset_index(drop=True)

        max_sharpe_point = None
        if not frontier.empty:
            sh = (frontier["return"] - self.rf_ann) / frontier["vol"].replace(0, np.nan)
            if sh.notna().any():
                i = int(sh.idxmax())
                max_sharpe_point = {
                    "vol": float(frontier.loc[i, "vol"]),
                    "return": float(frontier.loc[i, "return"]),
                    "sharpe": float(sh.loc[i]),
                }

        return {
            "cloud": cloud,
            "frontier": frontier,
            "analytic": analytic,
            "max_sharpe_point": max_sharpe_point,
            "n_samples": int(n_samples),
        }

    # ------------------------------------------------------------------
    # 2.8：历史压力情景 + 自定义冲击
    # ------------------------------------------------------------------
    def stress_test(
        self,
        weights: Mapping[str, float] | pd.Series,
        horizon: int = 5,
        top_n: int = 5,
        shocks: Mapping[str, float] | None = None,
    ) -> dict:
        w = self.normalize_weights(weights)
        rp = portfolio_returns(self.r, w)
        logp = np.log1p(rp.to_numpy(dtype=float))
        log_assets = np.log1p(self.r.to_numpy(dtype=float))
        n = len(logp)
        if horizon >= n:
            horizon = max(2, n // 4)

        cump = np.concatenate([[0.0], np.cumsum(logp)])
        cuma = np.vstack([np.zeros(log_assets.shape[1]), np.cumsum(log_assets, axis=0)])
        ends = np.arange(horizon, n + 1)
        p_win = np.expm1(cump[ends] - cump[ends - horizon])
        a_win = np.expm1(cuma[ends] - cuma[ends - horizon])

        worst = np.argsort(p_win)[: min(top_n, len(p_win))]
        scenarios = []
        for i in worst:
            d0, d1 = str(self.r.index[ends[i] - horizon]), str(self.r.index[ends[i] - 1])
            row = {
                "start": d0,
                "end": d1,
                "portfolio_return": float(p_win[i]),
                "asset_returns": {
                    s: float(a_win[i, j]) for j, s in enumerate(self.assets)
                },
            }
            if self.benchmark is not None:
                b = self.benchmark.to_numpy(dtype=float)
                logb = np.concatenate([[0.0], np.cumsum(np.log1p(b))])
                row["benchmark_return"] = float(np.expm1(logb[ends[i]] - logb[ends[i] - horizon]))
            scenarios.append(row)

        custom = []
        if shocks:
            base_r = w.to_numpy(dtype=float)
            for label, shock in shocks.items():
                hit = np.zeros(len(self.assets), dtype=float)
                if label in ("market", "大盘", "指数"):
                    hit[:] = float(shock)
                elif label.startswith("sector:"):
                    sec = label.split(":", 1)[1]
                    for j, s in enumerate(self.assets):
                        if self.sectors.get(s, "未分类") == sec:
                            hit[j] = float(shock)
                elif label in self.assets:
                    hit[self.assets.index(label)] = float(shock)
                else:
                    continue
                loss = float(base_r @ hit)
                custom.append({"shock": label, "shock_pct": float(shock), "portfolio_return": loss})

        return {
            "horizon_days": int(horizon),
            "as_of": self.as_of,
            "worst_historical": scenarios,
            "custom_shocks": custom,
        }

    # ------------------------------------------------------------------
    # 2.9：蒙特卡洛
    # ------------------------------------------------------------------
    def monte_carlo(
        self,
        weights: Mapping[str, float] | pd.Series,
        n_sim: int = 10000,
        horizon: int = 20,
        method: Literal["bootstrap", "normal", "student_t"] = "bootstrap",
    ) -> dict:
        w = self.normalize_weights(weights).to_numpy(dtype=float)
        rng = np.random.default_rng(self.seed)
        x = self.r.to_numpy(dtype=float)

        if method == "bootstrap":
            idx = rng.integers(0, len(x), size=(horizon, n_sim))
            sampled = x[idx]  # (H, S, N)
        else:
            mu = self.mu_daily.to_numpy(dtype=float)
            cov = self.cov_daily.to_numpy(dtype=float)
            chol = np.linalg.cholesky(
                cov + np.eye(len(mu)) * 1e-12
            )
            z = rng.standard_normal((horizon, n_sim, len(mu)))
            if method == "student_t":
                nu = 5.0
                chi = rng.chisquare(nu, size=(horizon, n_sim, 1)) / nu
                z = z / np.sqrt(chi)
            sampled = mu + z @ chol.T

        port = sampled @ w  # (H, S)
        terminal = np.expm1(port.sum(axis=0))
        var95 = float(max(-np.quantile(terminal, 0.05), 0.0))
        var99 = float(max(-np.quantile(terminal, 0.01), 0.0))
        tail = terminal[terminal <= np.quantile(terminal, 0.05)]
        cvar95 = float(max(-tail.mean(), 0.0)) if tail.size else var95

        return {
            "method": method,
            "n_sim": int(n_sim),
            "horizon": int(horizon),
            "as_of": self.as_of,
            "terminal_return_p05": float(np.quantile(terminal, 0.05)),
            "terminal_return_p50": float(np.quantile(terminal, 0.50)),
            "terminal_return_p95": float(np.quantile(terminal, 0.95)),
            "var_95": var95,
            "var_99": var99,
            "cvar_95": cvar95,
            "prob_loss": float((terminal < 0).mean()),
            "prob_loss_gt_10pct": float((terminal < -0.10).mean()),
            "terminal_returns": terminal,
        }

    # ------------------------------------------------------------------
    # 诊断信息
    # ------------------------------------------------------------------
    def diagnostics(self) -> dict:
        return {
            "as_of": self.as_of,
            "symbols": self.assets,
            "observations": int(len(self.r)),
            "start": str(self.r.index[0]),
            "end": str(self.r.index[-1]),
            "annualization": TRADING_DAYS_PER_YEAR,
            "cov": self.cov_info,
            "mu_method": "hist" if np.allclose(
                self.mu_daily.to_numpy(), self.r.mean().to_numpy()
            ) else "ewma",
            "rf_ann": self.rf_ann,
            "sectors": self.sectors,
            "panel": self.panel.summary(),
        }
