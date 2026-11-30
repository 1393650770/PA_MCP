"""重大财务决策注入与影响评估。

两条路径：
- historical(): 决策发生在过去，用真实后续行情做反事实对照（因果归因最干净）。
- forward():    从 as_of 起 bootstrap 未来路径，配对比较有无决策的终值分布。

设计依据见 docs/risk-model/08-financial-decisions.md。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Literal, Mapping

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta

from .compound import CompoundConfig, CompoundResult, CompoundingEngine
from .data import ReturnPanel
from .estimation import TRADING_DAYS_PER_YEAR

DecisionKind = Literal[
    "capital_injection", "capital_withdrawal", "weight_shift",
    "max_exposure", "max_weight", "rebalance_every", "target_vol",
    "fee_bps", "dd_policy",
]

_CONFIG_FIELDS = {
    "max_exposure", "max_weight", "rebalance_every", "target_vol", "fee_bps", "dd_policy",
}


@dataclass
class FinancialDecision:
    """一次重大财务决策。

    date: 'YYYY-MM-DD'（历史用真实日期；未来模拟用 as_of 之后的日期）
    kind: 见 DecisionKind
    value: 金额(float) / 比例字典({'pct':0.1}) / 目标权重字典 / 参数值字典
    label: 人类可读说明
    """

    date: str
    kind: str
    value: float | dict
    label: str = ""

    def describe(self) -> str:
        return f"{self.date} {self.kind} {self.value}" + (f" ({self.label})" if self.label else "")

    @staticmethod
    def _amount(value: float | dict, account_value: float) -> float:
        if isinstance(value, dict):
            if "amount" in value:
                return float(value["amount"])
            if "pct" in value:
                return float(value["pct"]) * float(account_value)
            raise ValueError("资金决策需要 amount 或 pct")
        return float(value)

    def apply(
        self,
        cfg: CompoundConfig,
        holdings: np.ndarray,
        cash: float,
        account_value: float,
    ) -> tuple[CompoundConfig, np.ndarray, float, dict]:
        """历史路径：修改配置/资金，返回新状态与事件记录。"""
        info: dict = {"kind": self.kind, "label": self.label, "value": self.value}

        if self.kind == "capital_injection":
            amount = self._amount(self.value, account_value)
            cash += amount
            info["cash_change"] = float(amount)
        elif self.kind == "capital_withdrawal":
            amount = min(self._amount(self.value, account_value), account_value)
            if cash >= amount:
                cash -= amount
            else:
                scale = max(0.0, (account_value - amount) / account_value) if account_value > 0 else 0.0
                holdings = holdings * scale
                cash = cash * scale
            info["cash_change"] = -float(amount)
        elif self.kind == "weight_shift":
            target = dict(self.value) if isinstance(self.value, Mapping) else {}
            cfg = replace(cfg, rule="fixed", base_weights=target)
            info["new_rule"] = "fixed"
        elif self.kind in _CONFIG_FIELDS:
            if self.kind == "dd_policy":
                v = dict(self.value)
                cfg = replace(
                    cfg,
                    dd_warning=float(v.get("warning", cfg.dd_warning)),
                    dd_de_risk=float(v.get("de_risk", cfg.dd_de_risk)),
                    dd_hard_stop=float(v.get("hard_stop", cfg.dd_hard_stop)),
                )
            else:
                cfg = replace(cfg, **{self.kind: self.value})
            info["new_value"] = self.value
        else:
            raise ValueError(f"未知决策类型: {self.kind}")

        return cfg, holdings, cash, info

    def apply_vectorized(
        self,
        cfg: CompoundConfig,
        weights: np.ndarray,
        holdings: np.ndarray,
        cash: np.ndarray,
        account_values: np.ndarray,
    ) -> tuple[CompoundConfig, np.ndarray, np.ndarray, np.ndarray, dict]:
        """未来路径：对所有模拟同时应用决策。"""
        info: dict = {"kind": self.kind, "label": self.label, "value": self.value}

        if self.kind == "capital_injection":
            if isinstance(self.value, dict) and "pct" in self.value:
                amounts = float(self.value["pct"]) * account_values
            else:
                amounts = np.full_like(cash, self._amount(self.value, float(np.mean(account_values))))
            cash = cash + amounts
            info["cash_change"] = float(np.mean(amounts))
            info["cash_change_arr"] = amounts
        elif self.kind == "capital_withdrawal":
            if isinstance(self.value, dict) and "pct" in self.value:
                requested = float(self.value["pct"]) * account_values
            else:
                requested = np.full_like(
                    cash, self._amount(self.value, float(np.mean(account_values)))
                )
            total = account_values
            take = np.minimum(requested, total)
            enough = cash >= take
            scale = np.where(enough, 1.0, np.maximum(0.0, (total - take) / np.maximum(total, 1e-12)))
            holdings = holdings * scale[None, :]
            cash = np.where(enough, cash - take, cash * scale)
            info["cash_change"] = -float(np.mean(take))
            info["cash_change_arr"] = -take
        elif self.kind == "weight_shift":
            cfg = replace(cfg, rule="fixed", base_weights=dict(self.value))
            info["new_rule"] = "fixed"
        elif self.kind in _CONFIG_FIELDS:
            if self.kind == "dd_policy":
                v = dict(self.value)
                cfg = replace(
                    cfg,
                    dd_warning=float(v.get("warning", cfg.dd_warning)),
                    dd_de_risk=float(v.get("de_risk", cfg.dd_de_risk)),
                    dd_hard_stop=float(v.get("hard_stop", cfg.dd_hard_stop)),
                )
            else:
                cfg = replace(cfg, **{self.kind: self.value})
            info["new_value"] = self.value
        else:
            raise ValueError(f"未知决策类型: {self.kind}")

        return cfg, weights, holdings, cash, info


@dataclass
class DecisionImpact:
    baseline: CompoundResult
    decision: CompoundResult
    events: list[dict] = field(default_factory=list)
    delta_final: float = 0.0
    delta_geometric: float = 0.0
    delta_max_drawdown: float = 0.0

    def to_dict(self) -> dict:
        return {
            "baseline": self.baseline.to_dict(),
            "decision": self.decision.to_dict(),
            "events": self.events,
            "delta_final": self.delta_final,
            "delta_geometric": self.delta_geometric,
            "delta_max_drawdown": self.delta_max_drawdown,
        }


class DecisionSimulator:
    """财务决策影响模拟器。"""

    def __init__(self, panel: ReturnPanel | pd.DataFrame, cfg: CompoundConfig | None = None):
        self.engine = CompoundingEngine(panel)
        self.cfg = cfg or CompoundConfig()
        self.r = self.engine.r
        self.assets = self.engine.assets
        self.as_of = self.engine.as_of

    # ------------------------------------------------------------------
    # 历史反事实
    # ------------------------------------------------------------------
    def historical(self, decisions: list[FinancialDecision]) -> DecisionImpact:
        base = self.engine.run(self.cfg, name="基准（无决策）")
        dec = self.engine.run(self.cfg, name="注入决策", decisions=decisions)
        return DecisionImpact(
            baseline=base,
            decision=dec,
            events=dec.applied_events,
            delta_final=dec.metrics["final_value"] - base.metrics["final_value"],
            delta_geometric=dec.metrics["geometric_return_ann"] - base.metrics["geometric_return_ann"],
            delta_max_drawdown=dec.metrics["max_drawdown"] - base.metrics["max_drawdown"],
        )

    # ------------------------------------------------------------------
    # 未来情景
    # ------------------------------------------------------------------
    def _future_dates(self, years: int) -> list[str]:
        start = pd.Timestamp(self.as_of)
        return [str(d)[:10] for d in pd.bdate_range(start + pd.offsets.BDay(1), periods=years * TRADING_DAYS_PER_YEAR)]

    def _map_decision_indices(
        self, decisions: list[FinancialDecision], future_dates: list[str]
    ) -> dict[int, list[FinancialDecision]]:
        lookup = {d: i for i, d in enumerate(future_dates)}
        hist_lookup = {str(d)[:10]: i for i, d in enumerate(self.r.index)}
        out: dict[int, list[FinancialDecision]] = {}
        for dec in decisions:
            ds = str(dec.date)[:10]
            if ds in lookup:
                out.setdefault(lookup[ds], []).append(dec)
                continue
            # 历史日期：按"距离历史样本起点多少个交易日"映射到未来路径的相同相对位置。
            # 这样"在复利第 1.5 年注资"的语义被保留，而不是把它当成未来某一天。
            if ds in hist_lookup:
                idx = min(hist_lookup[ds], len(future_dates) - 1)
                out.setdefault(idx, []).append(dec)
                continue
            # 支持 "+1y" / "+6m" / "+90d" 写法
            s = ds.strip().lower()
            try:
                if s.startswith("+") and s.endswith("y"):
                    target = pd.Timestamp(self.as_of) + relativedelta(years=int(s[1:-1]))
                elif s.startswith("+") and s.endswith("m"):
                    target = pd.Timestamp(self.as_of) + relativedelta(months=int(s[1:-1]))
                elif s.startswith("+") and s.endswith("d"):
                    target = pd.Timestamp(self.as_of) + pd.Timedelta(days=int(s[1:-1]))
                else:
                    raise ValueError
                idx = min(range(len(future_dates)), key=lambda i: abs(
                    pd.Timestamp(future_dates[i]) - target
                ))
                out.setdefault(idx, []).append(dec)
            except (ValueError, TypeError):
                raise ValueError(
                    f"决策日期 {ds} 无法映射：未来交易日内、历史样本内、或 +1y/+6m/+90d 相对写法均可"
                )
        return out

    @staticmethod
    def _percentiles(arr: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "p05": np.quantile(arr, 0.05, axis=1),
            "p50": np.quantile(arr, 0.50, axis=1),
            "p95": np.quantile(arr, 0.95, axis=1),
        }

    def forward(
        self,
        decisions: list[FinancialDecision],
        years: int = 5,
        n_sim: int = 1500,
        target_value: float | None = None,
        seed: int = 42,
        block: int = 1,
    ) -> dict:
        """从 as_of 起 bootstrap 未来路径，配对比较有无决策的终值分布。"""
        years = max(1, int(years))
        T = int(years * TRADING_DAYS_PER_YEAR)
        S = int(n_sim)
        x = self.r.to_numpy(dtype=float)
        rng = np.random.default_rng(seed)

        if block > 1:
            nb = int(np.ceil(T / block))
            starts = rng.integers(0, max(1, len(x) - block), size=(nb, S))
            chunks = [x[s : s + block] for s in starts]
            paths = np.concatenate(chunks, axis=0)[:T]
        else:
            idx_rows = rng.integers(0, len(x), size=(T, S))
            paths = x[idx_rows]

        future_dates = self._future_dates(years)
        events = self._map_decision_indices(decisions, future_dates)

        last_window = self.r.iloc[-self.cfg.lookback :]
        w0 = self.engine.target_weights(last_window, self.cfg).to_numpy(dtype=float)

        def run_pair(apply_events: bool) -> tuple[np.ndarray, np.ndarray, list[dict]]:
            cfg = self.cfg
            w = w0.copy()
            holdings = np.zeros((len(self.assets), S), dtype=float)
            cash = np.full(S, float(cfg.initial_capital), dtype=float)
            nav = np.zeros((T, S), dtype=float)
            peak = np.full(S, float(cfg.initial_capital), dtype=float)
            exposure = np.ones(S, dtype=float)
            applied: list[dict] = []
            prev_total = np.full(S, float(cfg.initial_capital), dtype=float)
            contributed = np.full(S, float(cfg.initial_capital), dtype=float)

            for t in range(T):
                base_cfg = cfg
                if apply_events and t in events:
                    for dec in events[t]:
                        cfg, w, holdings, cash, info = dec.apply_vectorized(
                            cfg, w, holdings, cash, prev_total
                        )
                        applied.append({"date": future_dates[t], **{
                            k: v for k, v in info.items() if k != "cash_change_arr"
                        }})
                        if "cash_change_arr" in info:
                            contributed = contributed + info["cash_change_arr"]
                    if cfg is not base_cfg:
                        w = self.engine.target_weights(last_window, cfg).to_numpy(dtype=float)

                # 再平衡（含回撤降仓）
                if cfg.rebalance_every > 0 and t % int(cfg.rebalance_every) == 0:
                    total = holdings.sum(axis=0) + cash
                    dd = np.maximum(0.0, 1.0 - total / np.maximum(peak, 1e-12))
                    if cfg.exposure_control:
                        exposure = np.select(
                            [dd >= cfg.dd_hard_stop, dd >= cfg.dd_de_risk, dd >= cfg.dd_warning],
                            [0.2, 0.5, 0.7], default=1.0,
                        )
                    invested = np.clip(exposure * float(cfg.max_exposure), 0.0, 1.0)
                    new_holdings = total[None, :] * (w[:, None] * invested[None, :])
                    fee = np.abs(new_holdings - holdings).sum(axis=0) * float(cfg.fee_bps) / 10_000.0
                    holdings = new_holdings
                    cash = total * (1.0 - invested) - fee

                holdings = holdings * (1.0 + paths[t].T)
                total = holdings.sum(axis=0) + cash
                nav[t] = total
                peak = np.maximum(peak, total)
                prev_total = total

            return nav, contributed, applied

        base_nav, base_contrib, _ = run_pair(False)
        dec_nav, dec_contrib, dec_events = run_pair(True)

        def summarize(nav: np.ndarray, contributed: np.ndarray) -> dict:
            terminal = nav[-1]
            maxdd = np.min(nav / np.maximum.accumulate(nav, axis=0) - 1.0, axis=0)
            years_arr = T / TRADING_DAYS_PER_YEAR
            # 用累计净投入（含注资/撤资）作为分母，否则注资会被误算成"投资收益"。
            geo = np.power(
                np.maximum(terminal, 1e-12) / np.maximum(contributed, 1e-12), 1.0 / years_arr
            ) - 1.0
            out = {
                "terminal_p05": float(np.quantile(terminal, 0.05)),
                "terminal_p50": float(np.quantile(terminal, 0.50)),
                "terminal_p95": float(np.quantile(terminal, 0.95)),
                "terminal_mean": float(terminal.mean()),
                "prob_loss": float((terminal < contributed).mean()),
                "prob_half": float((terminal < 0.5 * contributed).mean()),
                "median_geometric_ann": float(np.median(geo)),
                "max_dd_p50": float(abs(np.quantile(maxdd, 0.50))),
                "max_dd_p95": float(abs(np.quantile(maxdd, 0.05))),  # 5% 最差尾部 = 95% 置信最大回撤
            }
            if target_value is not None:
                out["prob_target"] = float((terminal >= float(target_value)).mean())
            return out

        base_sum = summarize(base_nav, base_contrib)
        dec_sum = summarize(dec_nav, dec_contrib)

        return {
            "as_of": self.as_of,
            "years": years,
            "n_sim": S,
            "block": block,
            "target_value": target_value,
            "baseline": base_sum,
            "decision": dec_sum,
            "delta_terminal_p50": dec_sum["terminal_p50"] - base_sum["terminal_p50"],
            "delta_prob_target": (
                dec_sum.get("prob_target", None) - base_sum.get("prob_target", None)
                if target_value is not None else None
            ),
            "baseline_band": self._percentiles(base_nav),
            "decision_band": self._percentiles(dec_nav),
            "events": dec_events,
            "event_specs": [d.describe() for d in decisions],
            "future_dates": future_dates,
            "assumption": "未来路径由历史整行 bootstrap 生成；每次再平衡使用 as_of 时点估计的 mu/Sigma（稳态假设），不在模拟中重估。",
        }
