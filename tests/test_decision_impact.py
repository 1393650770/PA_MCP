"""重大财务决策注入回归测试。"""

import numpy as np
import pandas as pd
import pytest

from pa_mcp.risklab import (
    CompoundConfig,
    DecisionSimulator,
    FinancialDecision,
    build_decision_dashboard,
)
from pa_mcp.risklab.data import from_returns_frame


@pytest.fixture
def panel():
    rng = np.random.default_rng(23)
    n = 700
    dates = pd.bdate_range("2023-01-02", periods=n)
    r = pd.DataFrame({
        "A": 0.0004 + rng.normal(0, 0.008, n),
        "B": 0.0003 + rng.normal(0, 0.011, n),
        "C": 0.0002 + rng.normal(0, 0.018, n),
    }, index=dates)
    return from_returns_frame(r, as_of=str(dates[-1])[:10])


def _sim(panel):
    return DecisionSimulator(panel, CompoundConfig(rule="risk_parity", lookback=150, rebalance_every=21))


def test_injection_increases_terminal_and_is_recorded(panel):
    sim = _sim(panel)
    d = FinancialDecision("2024-07-01", "capital_injection", 50_000, "追加本金")
    impact = sim.historical([d])
    assert impact.delta_final > 0
    assert impact.decision.metrics["final_value"] > impact.baseline.metrics["final_value"]
    assert impact.events[0]["date"] == "2024-07-01"
    assert impact.events[0]["cash_change"] == 50_000


def test_withdrawal_reduces_terminal(panel):
    sim = _sim(panel)
    d = FinancialDecision("2024-07-01", "capital_withdrawal", 40_000, "买房")
    impact = sim.historical([d])
    assert impact.delta_final < 0


def test_weight_shift_changes_held_weights(panel):
    sim = _sim(panel)
    d = FinancialDecision("2024-07-01", "weight_shift", {"A": 1.0}, "全仓A")
    impact = sim.historical([d])
    after = impact.decision.weights.loc["2024-07-01":]
    assert after["A"].iloc[-1] > 0.9
    assert impact.events[0]["new_rule"] == "fixed"


def test_no_decisions_forward_is_identical(panel):
    sim = _sim(panel)
    f = sim.forward([], years=2, n_sim=200)
    assert f["baseline"]["terminal_p50"] == pytest.approx(f["decision"]["terminal_p50"])
    assert f["delta_terminal_p50"] == pytest.approx(0.0)
    assert f["events"] == []


def test_forward_injection_raises_terminal_and_target_prob(panel):
    sim = _sim(panel)
    d = FinancialDecision("+6m", "capital_injection", 50_000, "半年后注资")
    f = sim.forward([d], years=3, n_sim=300, target_value=150_000)
    assert f["delta_terminal_p50"] > 0
    assert f["delta_prob_target"] >= 0
    assert f["decision"]["prob_loss"] <= f["baseline"]["prob_loss"] + 1e-9
    assert f["baseline"]["max_dd_p95"] >= f["baseline"]["max_dd_p50"]
    assert len(f["events"]) >= 1


def test_forward_withdrawal_reduces_terminal(panel):
    sim = _sim(panel)
    d = FinancialDecision("+6m", "capital_withdrawal", 30_000, "半年后抽资")
    f = sim.forward([d], years=3, n_sim=300)
    assert f["delta_terminal_p50"] < 0


def test_dashboard_renders(panel):
    sim = _sim(panel)
    d = FinancialDecision("2024-07-01", "capital_injection", 50_000)
    impact = sim.historical([d])
    future = sim.forward([d], years=2, n_sim=200, target_value=150_000)
    html = build_decision_dashboard({"impact": impact, "future": future})
    assert "<!DOCTYPE html>" in html
    assert "decision-history" in html
    assert "decision-band-base" in html
    assert "不构成投资建议" in html
