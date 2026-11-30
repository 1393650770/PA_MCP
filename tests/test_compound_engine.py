"""复利引擎回归测试（合成数据，验证复利数学与 walk-forward 无前视）。"""

import numpy as np
import pandas as pd
import pytest

from pa_mcp.risklab import (
    CompoundingEngine,
    CompoundConfig,
    build_compound_dashboard,
)
from pa_mcp.risklab.data import from_returns_frame


@pytest.fixture
def panel():
    rng = np.random.default_rng(11)
    n = 600
    dates = pd.bdate_range("2023-01-02", periods=n)
    r = pd.DataFrame({
        "A": 0.0005 + rng.normal(0, 0.008, n),
        "B": 0.0003 + rng.normal(0, 0.012, n),
        "C": 0.0002 + rng.normal(0, 0.020, n),
    }, index=dates)
    return from_returns_frame(r, as_of=str(dates[-1])[:10])


def test_fixed_rule_exact_compounding_with_constant_returns():
    n = 400
    dates = pd.bdate_range("2023-01-02", periods=n)
    r = pd.DataFrame({"A": np.full(n, 0.001), "B": np.full(n, 0.0005)}, index=dates)
    engine = CompoundingEngine(from_returns_frame(r))
    cfg = CompoundConfig(
        rule="fixed", lookback=100, rebalance_every=1, fee_bps=0,
        exposure_control=False, base_weights={"A": 0.5, "B": 0.5},
    )
    res = engine.run(cfg)
    expected = 100_000.0 * (1.00075 ** (n - 100))
    assert res.nav.iloc[-1] == pytest.approx(expected, rel=1e-6)
    assert res.metrics["variance_drag"] == pytest.approx(0.0, abs=1e-8)


def test_buy_and_hold_single_asset():
    n = 300
    dates = pd.bdate_range("2023-01-02", periods=n)
    r = pd.DataFrame({"A": np.full(n, 0.001), "B": np.zeros(n)}, index=dates)
    engine = CompoundingEngine(from_returns_frame(r))
    cfg = CompoundConfig(
        rule="fixed", lookback=100, rebalance_every=0, fee_bps=0,
        exposure_control=False, base_weights={"A": 1.0},
    )
    res = engine.run(cfg)
    assert res.metrics["rebalance_count"] == 1
    assert res.nav.iloc[-1] == pytest.approx(100_000.0 * 1.001 ** (n - 100), rel=1e-6)


def test_walkforward_uses_only_past_window(panel, monkeypatch):
    engine = CompoundingEngine(panel)
    seen = []
    original = engine.target_weights

    def spy(window, cfg):
        seen.append(str(window.index[-1])[:10])
        return original(window, cfg)

    monkeypatch.setattr(engine, "target_weights", spy)
    cfg = CompoundConfig(rule="fixed", lookback=120, rebalance_every=10, exposure_control=False)
    engine.run(cfg)
    first_decision_date = str(panel.returns.index[119])[:10]
    assert seen[0] == first_decision_date  # 决策日 t 只看到 t-1 的数据


def test_geometric_below_arithmetic_and_exposure_bounds(panel):
    engine = CompoundingEngine(panel)
    res = engine.run(CompoundConfig(rule="risk_parity", lookback=150, rebalance_every=21))
    m = res.metrics
    assert m["geometric_return_ann"] <= m["arithmetic_return_ann"] + 1e-10
    assert m["variance_drag"] >= -1e-10
    assert res.exposure.min() >= 0.0 and res.exposure.max() <= 1.0
    assert res.weights.to_numpy().min() >= -1e-10
    # 再平衡日之间权重会随行情漂移，允许 1 个百分点内的偏移
    assert np.allclose(res.weights.sum(axis=1).to_numpy(), res.exposure.to_numpy(), atol=0.01)


def test_compare_rules_and_frequencies(panel):
    engine = CompoundingEngine(panel)
    cfg = CompoundConfig(lookback=150, rebalance_every=21)
    comp, results = engine.compare_rules(cfg=cfg)
    assert len(comp) == 4
    freq, freq_results = engine.compare_frequencies(cfg=cfg)
    assert len(freq) == 5
    assert "每日" in freq.index and "不再平衡" in freq.index
    assert freq.loc["每日", "turnover_total"] >= freq.loc["每月", "turnover_total"]


def test_dashboard_renders(panel):
    engine = CompoundingEngine(panel)
    cfg = CompoundConfig(lookback=150, rebalance_every=21)
    comp, results = engine.compare_rules(cfg=cfg)
    freq, _ = engine.compare_frequencies(cfg=cfg)
    html = build_compound_dashboard({
        "diagnostics": {"as_of": panel.as_of, "lookback": cfg.lookback},
        "comparison": comp,
        "results": results,
        "frequency": freq,
        "primary": results["risk_parity"],
    })
    assert "<!DOCTYPE html>" in html
    assert "compound-nav" in html
    assert "compound-freq" in html
    assert "未连接任何实盘" in html
