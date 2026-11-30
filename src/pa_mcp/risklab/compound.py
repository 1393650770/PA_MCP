"""复利引擎：walk-forward 仓位决策 + 再平衡 + 回撤降仓。

核心原则：每个决策点只用过去 lookback 天估计 mu/Sigma，绝不看未来。
公式与依据见 docs/risk-model/06-compound-engine.md。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Literal, Mapping

import numpy as np
import pandas as pd

from .data import ReturnPanel
from .estimation import TRADING_DAYS_PER_YEAR, covariance, expected_returns
from .model import PortfolioRiskModel

Rule = Literal["fixed", "fractional_kelly", "kelly", "risk_parity", "target_vol"]


@dataclass
class CompoundConfig:
    rule: Rule = "fractional_kelly"
    initial_capital: float = 100_000.0
    lookback: int = 250
    rebalance_every: int = 21          # 交易日；21≈月，63≈季，1=日，0=不再平衡
    kelly_fraction: float = 0.30
    mu_shrink: float = 0.50
    target_vol: float = 0.15
    max_weight: float = 0.25
    max_exposure: float = 1.0
    fee_bps: float = 10.0
    cash_rate_ann: float = 0.0
    exposure_control: bool = True
    dd_warning: float = 0.10
    dd_de_risk: float = 0.12
    dd_hard_stop: float = 0.15
    dd_recovery: float = 0.05
    recovery_days: int = 20
    cov_method: str = "ledoit_wolf"
    base_weights: Mapping[str, float] | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["base_weights"] = None if self.base_weights is None else dict(self.base_weights)
        return d


@dataclass
class CompoundResult:
    name: str
    config: dict
    nav: pd.Series
    returns: pd.Series
    weights: pd.DataFrame
    exposure: pd.Series
    turnover: pd.Series
    metrics: dict = field(default_factory=dict)
    rebalances: list[dict] = field(default_factory=list)
    applied_events: list[dict] = field(default_factory=list)

    def to_dict(self, include_series: bool = False) -> dict:
        out = {
            "name": self.name,
            "config": self.config,
            "metrics": self.metrics,
            "rebalances": self.rebalances[-20:],
            "applied_events": self.applied_events,
        }
        if include_series:
            out["nav"] = {str(k): float(v) for k, v in self.nav.items()}
            out["returns"] = {str(k): float(v) for k, v in self.returns.items()}
            out["exposure"] = {str(k): float(v) for k, v in self.exposure.items()}
        return out


class CompoundingEngine:
    """基于风险估计的复利引擎（样本外滚动）。"""

    def __init__(self, panel: ReturnPanel | pd.DataFrame, seed: int = 42) -> None:
        self.panel = panel if hasattr(panel, "returns") else None
        self.r = panel.returns if self.panel is not None else pd.DataFrame(panel)
        self.assets = list(self.r.columns)
        self.as_of = str(self.r.index[-1])[:10]
        self.seed = int(seed)

    # ------------------------------------------------------------------
    # 仓位求解
    # ------------------------------------------------------------------
    @staticmethod
    def _project(v: np.ndarray, cap: float) -> np.ndarray:
        return PortfolioRiskModel._project_simplex_box(v, cap)

    def _solve_utility(self, linear: np.ndarray, cov: np.ndarray, cap: float) -> np.ndarray:
        """max linear·w - 0.5 w'Cw, w in capped simplex。"""
        n = len(linear)
        lmax = max(float(np.linalg.eigvalsh(cov).max()), 1e-12)
        eta = 1.0 / lmax
        w = self._project(np.ones(n) / n, cap)
        for _ in range(300):
            grad = -linear + cov @ w
            nw = self._project(w - eta * grad, cap)
            if np.max(np.abs(nw - w)) < 1e-10:
                w = nw
                break
            w = nw
        return w

    def _risk_parity(self, cov: np.ndarray, cap: float) -> np.ndarray:
        n = cov.shape[0]
        w = self._project(np.ones(n) / n, cap)
        target = np.ones(n) / n
        for _ in range(600):
            denom = max(float(w @ cov @ w), 1e-16)
            rc = w * (cov @ w) / denom
            factor = np.clip(target / np.maximum(rc, 1e-12), 0.5, 2.0) ** 0.5
            nw = self._project(w * factor, cap)
            if np.max(np.abs(nw - w)) < 1e-11:
                w = nw
                break
            w = nw
        return w

    def target_weights(self, window: pd.DataFrame, cfg: CompoundConfig) -> pd.Series:
        """用历史窗口求目标仓位（不含回撤降仓）。"""
        mu, _ = expected_returns(window, method="hist", annualize=True)
        cov, _ = covariance(window, method=cfg.cov_method, annualize=True)
        mu_v = mu.reindex(self.assets).fillna(0.0).to_numpy(dtype=float)
        c = cov.reindex(index=self.assets, columns=self.assets).to_numpy(dtype=float)
        cap = float(np.clip(cfg.max_weight, 1.0 / len(self.assets), 1.0))

        if cfg.rule == "fixed":
            base = cfg.base_weights or {s: 1.0 / len(self.assets) for s in self.assets}
            w = pd.Series(0.0, index=self.assets, dtype=float)
            for k, v in base.items():
                if k in w.index:
                    w[k] = float(v)
            return self._project(w.to_numpy(), cap) if w.sum() > 1 else w / w.sum()

        if cfg.rule in ("kelly", "fractional_kelly"):
            gamma = 1.0 if cfg.rule == "kelly" else float(cfg.kelly_fraction)
            linear = gamma * float(cfg.mu_shrink) * mu_v
            w = self._solve_utility(linear, c, cap)
            return pd.Series(w, index=self.assets)

        if cfg.rule == "risk_parity":
            return pd.Series(self._risk_parity(c, cap), index=self.assets)

        if cfg.rule == "target_vol":
            w_rp = self._risk_parity(c, cap)
            rp_vol = float(np.sqrt(max(w_rp @ c @ w_rp, 1e-16)))
            leverage = min(1.0, float(cfg.target_vol) / rp_vol) if rp_vol > 0 else 0.0
            return pd.Series(w_rp * leverage, index=self.assets)

        raise ValueError(f"未知仓位规则: {cfg.rule}")

    # ------------------------------------------------------------------
    # 回撤降仓
    # ------------------------------------------------------------------
    @staticmethod
    def _exposure_for_dd(dd: float, cfg: CompoundConfig) -> float:
        if dd >= cfg.dd_hard_stop:
            return 0.2
        if dd >= cfg.dd_de_risk:
            return 0.5
        if dd >= cfg.dd_warning:
            return 0.7
        return 1.0

    # ------------------------------------------------------------------
    # Walk-forward 回测
    # ------------------------------------------------------------------
    def run(
        self,
        cfg: CompoundConfig | None = None,
        name: str | None = None,
        decisions: list | None = None,
    ) -> CompoundResult:
        """运行 walk-forward 回测。

        decisions: 可选的财务决策事件列表（FinancialDecision）。
                   每个事件只在生效日之后改变配置或资金。
        """
        cfg = cfg or CompoundConfig()
        events_by_date: dict[str, list] = {}
        for d in (decisions or []):
            events_by_date.setdefault(str(d.date)[:10], []).append(d)
        applied_events: list[dict] = []
        n = len(self.r)
        lb = int(cfg.lookback)
        if n <= lb + 5:
            raise ValueError(f"样本不足：{n} 行，lookback={lb}")

        dates = list(self.r.index)
        r_arr = self.r.to_numpy(dtype=float)
        cap = float(cfg.initial_capital)
        fee_rate = float(cfg.fee_bps) / 10_000.0
        cash_daily = float(cfg.cash_rate_ann) / TRADING_DAYS_PER_YEAR

        holdings = np.zeros(len(self.assets), dtype=float)
        cash = cap
        exposure = 1.0
        peak = cap
        underwater = 0
        longest_uw = 0
        recovery_counter = 0

        nav_values: list[float] = []
        ret_values: list[float] = []
        exp_values: list[float] = []
        turn_values: list[float] = []
        weight_rows: list[np.ndarray] = []
        rebalances: list[dict] = []
        prev_value = cap

        for t in range(lb, n):
            value_before = float(holdings.sum() + cash)

            # 财务决策事件：在生效日改变资金或后续策略参数
            date_str = str(dates[t])[:10]
            for dec in events_by_date.get(date_str, []):
                cfg, holdings, cash, info = dec.apply(cfg, holdings, cash, value_before)
                applied_events.append({"date": date_str, **info})
                value_before = float(holdings.sum() + cash)

            # 回撤状态（只用到 t-1 的信息）
            dd = max(0.0, 1.0 - value_before / peak) if peak > 0 else 0.0
            if dd <= cfg.dd_recovery and exposure < 1.0:
                recovery_counter += 1
                if recovery_counter >= cfg.recovery_days:
                    exposure = 1.0
                    recovery_counter = 0
            elif exposure < 1.0:
                recovery_counter = 0

            need_rebalance = t == lb or (
                cfg.rebalance_every > 0
                and (t - lb) % int(cfg.rebalance_every) == 0
            )

            if need_rebalance:
                window = self.r.iloc[t - lb : t]
                target = self.target_weights(window, cfg)
                f = target.to_numpy(dtype=float)
                if cfg.exposure_control:
                    exposure = self._exposure_for_dd(dd, cfg)
                f_actual = np.clip(f * exposure * float(cfg.max_exposure), 0.0, 1.0)
                total = value_before
                new_holdings = total * f_actual
                new_cash = total * (1.0 - f_actual.sum())
                turnover = float(np.abs(new_holdings - holdings).sum() / total) if total > 0 else 0.0
                fee = total * turnover * (float(cfg.fee_bps) / 10_000.0)
                holdings = new_holdings
                cash = new_cash - fee
                rebalances.append({
                    "date": str(dates[t])[:10],
                    "turnover": turnover,
                    "fee": float(fee),
                    "exposure": float(exposure),
                    "weights": {s: float(w) for s, w in zip(self.assets, f_actual) if w > 1e-6},
                })
            else:
                turnover = 0.0
                # 降仓触发时立即降暴露（不等到下次再平衡）
                if cfg.exposure_control:
                    new_exp = self._exposure_for_dd(dd, cfg)
                    if new_exp < exposure:
                        total = value_before
                        scale = new_exp / exposure if exposure > 0 else 0.0
                        holdings = holdings * scale
                        cash = total - holdings.sum()
                        exposure = new_exp

            # 当日收益作用于持仓
            holdings = holdings * (1.0 + r_arr[t])
            cash *= 1.0 + cash_daily
            value_after = float(holdings.sum() + cash)
            daily_ret = value_after / prev_value - 1.0 if prev_value > 0 else 0.0

            nav_values.append(value_after)
            ret_values.append(float(daily_ret))
            exp_values.append(float(exposure))
            turn_values.append(float(turnover))
            weight_rows.append(holdings / value_after if value_after > 0 else holdings)

            if value_after > peak:
                peak = value_after
                underwater = 0
                recovery_counter = 0
            else:
                underwater += 1
                longest_uw = max(longest_uw, underwater)
            prev_value = value_after

        idx = [str(d)[:10] for d in dates[lb:]]
        nav = pd.Series(nav_values, index=idx, name="nav")
        rets = pd.Series(ret_values, index=idx, name="return")
        expo = pd.Series(exp_values, index=idx, name="exposure")
        turn = pd.Series(turn_values, index=idx, name="turnover")
        weights = pd.DataFrame(weight_rows, index=idx, columns=self.assets)

        years = max(len(nav) / TRADING_DAYS_PER_YEAR, 1e-9)
        final = float(nav.iloc[-1])
        geo = (final / cap) ** (1.0 / years) - 1.0 if final > 0 else -1.0
        # 可比口径：把「算术平均日收益」复利 252 天，与实际几何年化做同样的一年复利。
        # 若用 mean*252（线性年化），常数收益下也会出现假的"负波动拖累"。
        mean_daily = float(rets.mean())
        arith = float((1.0 + mean_daily) ** TRADING_DAYS_PER_YEAR - 1.0) if mean_daily > -1.0 else -1.0
        vol = float(rets.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
        dd_series = nav / nav.cummax() - 1.0
        mdd = float(-dd_series.min())
        downside = np.minimum(rets.to_numpy(dtype=float), 0.0)
        dstd = float(np.sqrt(np.mean(downside**2)) * np.sqrt(TRADING_DAYS_PER_YEAR))

        metrics = {
            "as_of": self.as_of,
            "rule": str(cfg.rule),
            "initial_capital": cap,
            "final_value": final,
            "total_return": final / cap - 1.0,
            "years": years,
            "geometric_return_ann": geo,
            "arithmetic_return_ann": arith,
            "variance_drag": arith - geo,
            "annual_vol": vol,
            "sharpe": float((geo - float(cfg.cash_rate_ann)) / vol) if vol > 0 else 0.0,
            "sortino": float((geo - float(cfg.cash_rate_ann)) / dstd) if dstd > 0 else 0.0,
            "calmar": float(geo / mdd) if mdd > 0 else None,
            "max_drawdown": mdd,
            "longest_underwater_days": int(longest_uw),
            "turnover_total": float(turn.sum()),
            "fees_total": float(turn.sum() * cap * fee_rate),  # 近似：按初始资金计
            "rebalance_count": len(rebalances),
            "exposure_avg": float(expo.mean()),
            "observations": int(len(nav)),
            "walkforward_start": idx[0],
            "cov_method": cfg.cov_method,
        }

        return CompoundResult(
            name=name or str(cfg.rule),
            config=cfg.to_dict(),
            nav=nav,
            returns=rets,
            weights=weights,
            exposure=expo,
            turnover=turn,
            metrics=metrics,
            rebalances=rebalances,
            applied_events=applied_events,
        )

    # ------------------------------------------------------------------
    # 对比
    # ------------------------------------------------------------------
    def compare_rules(
        self, rules: list[str] | None = None, cfg: CompoundConfig | None = None
    ) -> tuple[pd.DataFrame, dict[str, CompoundResult]]:
        base = cfg or CompoundConfig()
        rules = rules or ["fixed", "fractional_kelly", "risk_parity", "target_vol"]
        results: dict[str, CompoundResult] = {}
        for rule in rules:
            c = CompoundConfig(**{**base.to_dict(), "rule": rule})
            results[rule] = self.run(c, name=rule)
        rows = []
        for name, res in results.items():
            row = {"方案": name}
            row.update(res.metrics)
            rows.append(row)
        return pd.DataFrame(rows).set_index("方案"), results

    def compare_frequencies(
        self,
        freqs: list[int] | None = None,
        cfg: CompoundConfig | None = None,
    ) -> tuple[pd.DataFrame, dict[str, CompoundResult]]:
        base = cfg or CompoundConfig()
        freqs = freqs or [1, 5, 21, 63, 0]
        results: dict[str, CompoundResult] = {}
        labels = {1: "每日", 5: "每周", 21: "每月", 63: "每季", 0: "不再平衡"}
        for f in freqs:
            c = CompoundConfig(**{**base.to_dict(), "rebalance_every": f})
            key = labels.get(f, f"{f}日")
            results[key] = self.run(c, name=key)
        rows = []
        for name, res in results.items():
            row = {"频率": name}
            row.update(res.metrics)
            rows.append(row)
        return pd.DataFrame(rows).set_index("频率"), results
