"""财务生命周期统一模型：多资产收益 + 资产负债 + 重大财务行为。

时间步为月；投资收益来自 MultiAssetForecaster 的 filtered historical simulation；
所有财务行为作为事件注入。详见 docs/risk-model/12-lifecycle-model.md。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from .data import ReturnPanel
from .forecast import AssetInfo, MultiAssetForecaster, load_multiasset_panel

MONTHS_PER_YEAR = 12
TRADING_DAYS_PER_MONTH = 21


@dataclass
class FinancialEvent:
    """一次重大财务行为。

    kind 见 docs/risk-model/12-lifecycle-model.md §12.3。
    一次性事件用 date；周期性事件用 every_months / start_date / end_date。
    """

    kind: str
    amount: float = 0.0
    date: str | None = None
    every_months: int = 1
    start_date: str | None = None
    end_date: str | None = None
    rate: float = 0.0
    term_months: int = 0
    inflation: float = 0.0
    months: tuple[int, ...] = ()
    label: str = ""

    def describe(self) -> str:
        bits = [self.kind]
        if self.amount:
            bits.append(f"¥{self.amount:,.0f}")
        if self.date:
            bits.append(str(self.date))
        if self.every_months != 1:
            bits.append(f"每{self.every_months}月")
        if self.rate:
            bits.append(f"利率{self.rate:.2%}")
        if self.label:
            bits.append(f"({self.label})")
        return " ".join(bits)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["months"] = list(self.months)
        return d


@dataclass
class LifeCycleConfig:
    initial_assets: float = 200_000.0
    initial_cash: float = 50_000.0
    initial_debt: float = 0.0
    years: int = 10
    n_sim: int = 2000
    target_net_worth: float = 5_000_000.0
    withdrawal_rate: float = 0.04
    seed: int = 42
    lookback: int = 250

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class LifeCycleResult:
    name: str
    months: np.ndarray
    net_worth: np.ndarray
    assets: np.ndarray
    cash: np.ndarray
    debt: np.ndarray
    financial_independence_month: np.ndarray
    metrics: dict = field(default_factory=dict)
    events: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "metrics": self.metrics,
            "events": self.events,
        }


class LifeCycleSimulator:
    """把多资产收益分布与重大财务行为合并，做未来净资产预测。"""

    def __init__(
        self,
        panel: ReturnPanel | pd.DataFrame,
        infos: list[AssetInfo] | None,
        weights: Mapping[str, float],
        cfg: LifeCycleConfig | None = None,
    ) -> None:
        self.r = panel.returns if hasattr(panel, "returns") else pd.DataFrame(panel)
        self.infos = infos or []
        self.cfg = cfg or LifeCycleConfig()
        self.symbols = [s for s in self.r.columns if float(weights.get(s, 0)) > 0]
        if not self.symbols:
            raise ValueError("权重为空：至少需要一个正权重资产")
        w = pd.Series({s: float(weights.get(s, 0)) for s in self.symbols}, dtype=float)
        self.weights = (w / w.sum()).to_dict()
        self.forecaster = MultiAssetForecaster(
            self.r, self.infos, lookback=self.cfg.lookback, seed=self.cfg.seed
        )
        self.as_of = str(self.r.index[-1])[:10]
        self._monthly_cache: np.ndarray | None = None

    # ------------------------------------------------------------------
    # 月度收益样本池
    # ------------------------------------------------------------------
    def monthly_returns(self) -> np.ndarray:
        """返回 (months, n_sim) 的组合月度收益样本（参数稳态假设）。"""
        if self._monthly_cache is not None:
            return self._monthly_cache
        months = int(self.cfg.years * MONTHS_PER_YEAR)
        n_sim = int(self.cfg.n_sim)
        rng = np.random.default_rng(self.cfg.seed)
        fitted = {}
        for s in self.symbols:
            window = self.r[s].iloc[-self.cfg.lookback :].to_numpy(dtype=float)
            mu, sigma, resid, _ = self.forecaster._fit(window)
            fitted[s] = (mu, sigma, resid)

        out = np.zeros((months, n_sim), dtype=float)
        for m in range(months):
            port = np.zeros(n_sim, dtype=float)
            for s in self.symbols:
                mu, sigma, resid = fitted[s]
                draws = rng.choice(resid, size=(TRADING_DAYS_PER_MONTH, n_sim), replace=True)
                # 21 个独立同分布日收益之和：均值 21μ，标准差 σ√21。
                asset_month = mu * TRADING_DAYS_PER_MONTH + sigma * draws.sum(axis=0)
                port += float(self.weights[s]) * asset_month
            out[m] = port
        self._monthly_cache = out
        return out

    # ------------------------------------------------------------------
    # 事件工具
    # ------------------------------------------------------------------
    @staticmethod
    def _month_index(date: str | None, month_dates: list[str], default: int) -> int:
        if not date:
            return default
        ds = str(date)[:7]
        for i, d in enumerate(month_dates):
            if str(d)[:7] == ds:
                return i
        return default

    @staticmethod
    def _pay_from_cash(cash: np.ndarray, assets: np.ndarray, need: np.ndarray):
        """现金不足时卖出资产补足；资产也不够则只支付可支付部分，绝不允许现金变负。

        现金变负会让后续 dca 的 min(cash, amount) 变成负数，反过来把资产也变负，
        造成虚假的债务螺旋。这里从源头截断。
        """
        need = np.minimum(np.maximum(need, 0.0), cash + assets)
        short = np.maximum(0.0, need - cash)
        sold = np.minimum(np.maximum(assets, 0.0), short)
        return cash - need + sold, assets - sold, sold

    # ------------------------------------------------------------------
    # 主模拟
    # ------------------------------------------------------------------
    def run(
        self,
        events: Iterable[FinancialEvent],
        name: str = "scenario",
        exclude: set[int] | None = None,
    ) -> LifeCycleResult:
        cfg = self.cfg
        months = int(cfg.years * MONTHS_PER_YEAR)
        n_sim = int(cfg.n_sim)
        monthly = self.monthly_returns()
        month_dates = [
            str((pd.Timestamp(self.as_of) + pd.DateOffset(months=m + 1)))[:10]
            for m in range(months)
        ]

        events = list(events)
        active = [e for i, e in enumerate(events) if i not in (exclude or set())]
        idx = {i: self._month_index(e.date, month_dates, 0) for i, e in enumerate(active)}

        assets = np.full(n_sim, float(cfg.initial_assets))
        cash = np.full(n_sim, float(cfg.initial_cash))
        debt = np.full(n_sim, float(cfg.initial_debt))
        mortgage_state: dict[int, float] = {}

        nw = np.zeros((months, n_sim), dtype=float)
        a_hist = np.zeros((months, n_sim), dtype=float)
        c_hist = np.zeros((months, n_sim), dtype=float)
        d_hist = np.zeros((months, n_sim), dtype=float)
        fi_month = np.full(n_sim, -1, dtype=int)

        monthly_income = np.zeros(n_sim, dtype=float)
        monthly_expense = np.zeros(n_sim, dtype=float)
        retired = False

        for m in range(months):
            # 1. 投资收益
            assets = assets * (1.0 + monthly[m])

            monthly_income[:] = 0.0
            monthly_expense[:] = 0.0

            for i, e in enumerate(active):
                k = e.kind
                start_m = self._month_index(e.start_date, month_dates, 0)
                end_m = self._month_index(e.end_date, month_dates, months - 1)
                periodic = start_m <= m <= end_m and (m - start_m) % max(1, e.every_months) == 0
                one_off = e.date is not None and idx[i] == m
                infl = (1.0 + float(e.inflation)) ** (m / MONTHS_PER_YEAR)
                amt = float(e.amount) * infl

                if k == "salary" and periodic and not retired:
                    cash += amt
                    monthly_income += amt
                elif k == "bonus" and (m % MONTHS_PER_YEAR + 1) in e.months and not retired:
                    cash += amt
                    monthly_income += amt
                elif k == "living_expense" and periodic:
                    cash, assets, _ = self._pay_from_cash(cash, assets, np.full(n_sim, amt))
                    monthly_expense += amt
                elif k == "tuition" and periodic:
                    cash, assets, _ = self._pay_from_cash(cash, assets, np.full(n_sim, amt))
                    monthly_expense += amt
                elif k == "rent_income" and periodic:
                    cash += amt
                    monthly_income += amt
                elif k == "dca" and periodic:
                    invest = np.clip(cash, 0.0, amt)
                    cash -= invest
                    assets += invest
                elif k == "dividend" and periodic:
                    div = assets * float(e.rate) / MONTHS_PER_YEAR
                    if e.label == "cash":
                        cash += div
                    else:
                        assets += div
                    monthly_income += div
                elif k == "lump_sum_income" and one_off:
                    cash += amt
                    monthly_income += amt
                elif k == "lump_sum_expense" and one_off:
                    cash, assets, _ = self._pay_from_cash(cash, assets, np.full(n_sim, amt))
                    monthly_expense += amt
                elif k == "asset_purchase" and one_off:
                    invest = np.clip(cash, 0.0, amt)
                    cash -= invest
                    assets += invest
                elif k == "asset_sale" and one_off:
                    sell = min(float(amt), max(0.0, float(assets.mean())))
                    assets = np.maximum(0.0, assets - sell)
                    cash += sell
                elif k == "debt_take" and one_off:
                    cash += amt
                    debt += amt
                    mortgage_state[i] = float(amt)
                elif k == "debt_repay_extra" and one_off:
                    pay = np.minimum(cash, np.minimum(debt, amt))
                    cash -= pay
                    debt -= pay
                elif k == "mortgage" and periodic:
                    if i not in mortgage_state:
                        # 首次生效：借入本金（用于买房），负债增加、净资产不变。
                        principal0 = float(e.amount) if e.amount else float(debt.mean())
                        mortgage_state[i] = principal0
                        debt += principal0
                    principal0 = mortgage_state[i]
                    if principal0 <= 0 or e.term_months <= 0:
                        continue
                    mr = float(e.rate) / MONTHS_PER_YEAR
                    payment = principal0 * mr / (1.0 - (1.0 + mr) ** (-e.term_months)) if mr > 0 else principal0 / e.term_months
                    interest = debt * mr
                    principal_pay = np.maximum(0.0, payment - interest)
                    principal_pay = np.minimum(principal_pay, debt)
                    total_pay = interest + principal_pay
                    cash, assets, _ = self._pay_from_cash(cash, assets, total_pay)
                    debt -= principal_pay
                    monthly_expense += total_pay
                elif k == "tax" and periodic:
                    base = monthly_income if e.label != "gain" else np.maximum(0.0, monthly[m]) * assets
                    tax = np.maximum(0.0, base) * float(e.rate)
                    cash, assets, _ = self._pay_from_cash(cash, assets, tax)
                    monthly_expense += tax
                elif k == "withdrawal_plan" and periodic:
                    cash, assets, _ = self._pay_from_cash(cash, assets, np.full(n_sim, amt))
                    monthly_expense += amt
                elif k == "retire" and one_off:
                    retired = True

            net = assets + cash - debt
            nw[m] = net
            a_hist[m] = assets
            c_hist[m] = cash
            d_hist[m] = debt

            # 财务自由：被动收入（按安全提取率）覆盖当期支出
            passive = assets * float(cfg.withdrawal_rate) / MONTHS_PER_YEAR
            newly = (fi_month < 0) & (passive >= np.maximum(monthly_expense, 1.0))
            fi_month[newly] = m

        final_nw = nw[-1]
        fi_years = np.where(fi_month >= 0, (fi_month + 1) / MONTHS_PER_YEAR, np.nan)
        metrics = {
            "as_of": self.as_of,
            "years": cfg.years,
            "n_sim": n_sim,
            "initial_net_worth": float(cfg.initial_assets + cfg.initial_cash - cfg.initial_debt),
            "final_p05": float(np.quantile(final_nw, 0.05)),
            "final_p50": float(np.quantile(final_nw, 0.50)),
            "final_p95": float(np.quantile(final_nw, 0.95)),
            "prob_target": float((final_nw >= float(cfg.target_net_worth)).mean()),
            "prob_ruined": float((final_nw <= 0).mean()),
            "target_net_worth": float(cfg.target_net_worth),
            "fi_prob": float(np.isfinite(fi_years).mean()),
            "fi_years_p50": float(np.nanmedian(fi_years)) if np.isfinite(fi_years).any() else None,
            "fi_years_p90": float(np.nanquantile(fi_years, 0.90)) if np.isfinite(fi_years).any() else None,
            "final_assets_p50": float(np.quantile(a_hist[-1], 0.50)),
            "final_cash_p50": float(np.quantile(c_hist[-1], 0.50)),
            "final_debt_p50": float(np.quantile(d_hist[-1], 0.50)),
        }

        return LifeCycleResult(
            name=name,
            months=np.arange(1, months + 1),
            net_worth=nw,
            assets=a_hist,
            cash=c_hist,
            debt=d_hist,
            financial_independence_month=fi_month,
            metrics=metrics,
            events=[e.describe() for e in active],
        )

    def attribute(
        self, events: Iterable[FinancialEvent], name: str = "all"
    ) -> tuple[LifeCycleResult, dict[str, float]]:
        """边际影响：完整情景中位数 − 去掉该事件后的中位数。"""
        events = list(events)
        full = self.run(events, name=name)
        impacts: dict[str, float] = {}
        for i, e in enumerate(events):
            without = self.run(events, name=f"without_{i}", exclude={i})
            impacts[e.describe()] = full.metrics["final_p50"] - without.metrics["final_p50"]
        return full, impacts
