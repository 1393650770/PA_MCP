"""财务生命周期模型回归测试（合成数据）。"""

import numpy as np
import pandas as pd
import pytest

from pa_mcp.risklab import (
    FinancialEvent,
    LifeCycleConfig,
    LifeCycleSimulator,
    build_lifecycle_dashboard,
)


@pytest.fixture
def panel():
    dates = pd.bdate_range("2024-01-01", periods=500)
    idx = [str(d)[:10] for d in dates]
    r = pd.DataFrame({
        "A": np.zeros(len(idx)),
        "B": np.zeros(len(idx)),
    }, index=idx)
    return r


def _sim(panel, **kw):
    cfg = LifeCycleConfig(
        initial_assets=100_000, initial_cash=50_000, years=2, n_sim=100,
        target_net_worth=200_000, **kw
    )
    return LifeCycleSimulator(panel, [], {"A": 0.5, "B": 0.5}, cfg)


def test_zero_returns_no_events_preserves_net_worth(panel):
    sim = _sim(panel)
    res = sim.run([])
    assert res.metrics["final_p50"] == pytest.approx(150_000, rel=1e-6)
    assert res.metrics["final_assets_p50"] == pytest.approx(100_000, rel=1e-6)
    assert res.metrics["final_cash_p50"] == pytest.approx(50_000, rel=1e-6)


def test_salary_and_expense_change_cash(panel):
    sim = _sim(panel)
    res = sim.run([
        FinancialEvent("salary", amount=10_000),
        FinancialEvent("living_expense", amount=4_000),
    ])
    # 24 个月，每月净流入 6000
    assert res.metrics["final_p50"] == pytest.approx(150_000 + 24 * 6_000, rel=1e-6)


def test_dca_moves_cash_to_assets(panel):
    sim = _sim(panel)
    res = sim.run([FinancialEvent("dca", amount=5_000)])
    # 初始现金只有 5 万，定投最多只能从现金转入 5 万（10 个月后现金耗尽）
    assert res.metrics["final_assets_p50"] == pytest.approx(150_000, rel=1e-6)
    assert res.metrics["final_cash_p50"] == pytest.approx(0.0, abs=1e-6)
    assert res.metrics["final_p50"] == pytest.approx(150_000, rel=1e-6)


def test_lump_sum_expense_sells_assets_when_cash_insufficient(panel):
    sim = _sim(panel)
    res = sim.run([FinancialEvent("lump_sum_expense", amount=200_000, date="2024-06-01")])
    # 现金 5 万 + 资产 10 万全部卖出也只够 15 万，剩余 5 万支出无法支付，
    # 净资产下限为 0（不允许负现金造成的债务螺旋）
    assert res.metrics["final_p50"] == pytest.approx(0.0, abs=1e-6)
    assert res.metrics["prob_ruined"] == pytest.approx(1.0)


def test_mortgage_creates_debt_and_amortizes(panel):
    sim = _sim(panel)
    res = sim.run([FinancialEvent(
        "mortgage", amount=120_000, rate=0.06, term_months=24, start_date="2024-01-01"
    )])
    # 初始净资产不变（借钱+房产不在模型内），24 个月后还清
    assert res.metrics["final_debt_p50"] == pytest.approx(0.0, abs=1.0)
    assert res.metrics["final_cash_p50"] < 50_000


def test_retirement_stops_salary(panel):
    sim = _sim(panel)
    retire_date = str(pd.Timestamp(panel.index[-1]) + pd.DateOffset(months=12))[:10]
    events = [
        FinancialEvent("salary", amount=10_000),
        FinancialEvent("retire", date=retire_date),
    ]
    res = sim.run(events)
    assert res.metrics["final_cash_p50"] == pytest.approx(50_000 + 12 * 10_000, rel=1e-6)


def test_attribute_and_dashboard(panel):
    sim = _sim(panel)
    events = [
        FinancialEvent("salary", amount=10_000),
        FinancialEvent("living_expense", amount=4_000),
        FinancialEvent("lump_sum_expense", amount=20_000, date="2025-06-01"),
    ]
    full, impacts = sim.attribute(events)
    assert len(impacts) == 3
    assert impacts["salary ¥10,000"] > 0
    assert impacts[next(k for k in impacts if k.startswith("living_expense"))] < 0
    baseline = sim.run([])
    html = build_lifecycle_dashboard({
        "diagnostics": {"as_of": panel.index[-1]},
        "results": {"baseline": baseline, "full": full},
        "primary": full, "baseline": baseline, "impacts": impacts,
    })
    assert "<!DOCTYPE html>" in html
    assert "life-networth" in html
    assert "未连接任何下单或银行通道" in html
