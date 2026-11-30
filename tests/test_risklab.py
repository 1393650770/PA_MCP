"""投资组合风险模型回归测试（纯合成数据，不依赖本地库）。"""

import numpy as np
import pandas as pd
import pytest

from pa_mcp.risklab import PortfolioRiskModel, build_dashboard, covariance
from pa_mcp.risklab.data import from_returns_frame
from pa_mcp.risklab.measures import (
    cvar_historical,
    max_drawdown,
    risk_contributions,
    var_historical,
)


@pytest.fixture
def returns():
    rng = np.random.default_rng(7)
    n, k = 400, 4
    cov = np.array([
        [1.0, 0.5, 0.1, 0.0],
        [0.5, 1.0, 0.2, 0.1],
        [0.1, 0.2, 1.0, 0.6],
        [0.0, 0.1, 0.6, 1.0],
    ]) * 0.0004
    x = rng.multivariate_normal(np.array([0.0004, 0.0002, 0.0006, 0.0001]), cov, size=n)
    dates = pd.bdate_range("2024-01-01", periods=n)
    return pd.DataFrame(x, index=dates, columns=["A", "B", "C", "D"])


def _model(returns, **kwargs):
    return PortfolioRiskModel(
        from_returns_frame(returns, as_of=str(returns.index[-1])[:10]), **kwargs
    )


def test_covariance_methods_are_psd(returns):
    for method in ("sample", "ewma", "ledoit_wolf", "oas"):
        cov, info = covariance(returns, method=method, annualize=False)
        assert cov.shape == (4, 4)
        assert np.allclose(cov.to_numpy(), cov.to_numpy().T)
        assert np.linalg.eigvalsh(cov.to_numpy()).min() > -1e-12
        if method in ("ledoit_wolf", "oas"):
            assert 0.0 <= info["shrinkage"] <= 1.0


def test_annualization(returns):
    cov, _ = covariance(returns, method="sample", annualize=True)
    daily, _ = covariance(returns, method="sample", annualize=False)
    assert np.allclose(cov.to_numpy(), daily.to_numpy() * 252)


def test_portfolio_metrics_and_risk_contributions(returns):
    m = _model(returns)
    w = {"A": 0.4, "B": 0.3, "C": 0.2, "D": 0.1}
    rep = m.analyze(w)
    ec = rep.metrics["expected_return_ann"]
    vol = rep.metrics["volatility_ann"]
    expected = m.mu_ann @ rep.weights
    expected_vol = np.sqrt(rep.weights.to_numpy() @ m.cov_ann.to_numpy() @ rep.weights.to_numpy())
    assert ec == pytest.approx(expected, rel=1e-10)
    assert vol == pytest.approx(expected_vol, rel=1e-10)
    assert rep.contributions["pct"].sum() == pytest.approx(1.0, abs=1e-10)
    assert rep.sector_contributions["pct"].sum() == pytest.approx(1.0, abs=1e-9)


def test_var_cvar_ordering(returns):
    m = _model(returns)
    rep = m.analyze({"A": 0.5, "B": 0.5})
    assert 0 < rep.metrics["var_95_hist"] <= rep.metrics["cvar_95"]
    assert rep.metrics["var_99_hist"] >= rep.metrics["var_95_hist"]
    assert np.isfinite(rep.metrics["var_95_cornish_fisher"])
    assert rep.metrics["cvar_99"] >= rep.metrics["cvar_95"]


def test_drawdown_and_tail_helpers():
    rp = pd.Series([0.1, -0.2, 0.05, -0.1])
    mdd, nav, dd = max_drawdown(rp)
    assert mdd > 0
    assert nav.iloc[-1] == pytest.approx(1.1 * 0.8 * 1.05 * 0.9)
    assert dd.max() == 0
    assert cvar_historical(rp, 0.95) >= var_historical(rp, 0.95)


def test_optimizers_respect_constraints(returns):
    m = _model(returns)
    for obj in ("equal_weight", "min_variance", "max_sharpe", "risk_parity", "hrp"):
        res = m.optimize(obj, max_weight=0.4)
        assert res.weights.sum() == pytest.approx(1.0, abs=1e-8)
        assert res.weights.min() >= -1e-10
        assert res.weights.max() <= 0.4 + 1e-8


def test_min_variance_is_lowest(returns):
    m = _model(returns)
    mv = m.optimize("min_variance", max_weight=0.4)
    ew = m.optimize("equal_weight", max_weight=0.4)
    v_mv = np.sqrt(mv.weights @ m.cov_ann @ mv.weights)
    v_ew = np.sqrt(ew.weights @ m.cov_ann @ ew.weights)
    assert v_mv <= v_ew + 1e-10


def test_risk_parity_balances_contributions(returns):
    m = _model(returns)
    rp = m.optimize("risk_parity", max_weight=1.0)
    rc = risk_contributions(rp.weights, m.cov_ann)["pct"]
    assert rc.max() - rc.min() < 0.05


def test_frontier_shape(returns):
    m = _model(returns)
    ef = m.efficient_frontier(n_samples=500, n_points=15, max_weight=0.4)
    assert not ef["cloud"].empty
    assert not ef["frontier"].empty
    assert not ef["analytic"].empty
    assert ef["max_sharpe_point"] is not None


def test_stress_custom_shock(returns):
    m = _model(returns)
    st = m.stress_test({"A": 1.0}, horizon=5, top_n=3, shocks={"A": -0.1})
    assert st["custom_shocks"][0]["portfolio_return"] == pytest.approx(-0.1)
    assert len(st["worst_historical"]) == 3


def test_monte_carlo_is_reproducible(returns):
    m = _model(returns)
    w = {"A": 0.5, "B": 0.5}
    a = m.monte_carlo(w, n_sim=500, horizon=10)
    b = m.monte_carlo(w, n_sim=500, horizon=10)
    assert np.allclose(a["terminal_returns"], b["terminal_returns"])
    assert a["var_95"] >= 0 and a["cvar_95"] >= a["var_95"]


def test_compare_and_dashboard(returns):
    m = _model(returns)
    comp, reports = m.compare({
        "集中": {"A": 0.8, "B": 0.2},
        "分散": {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25},
    })
    assert len(comp) == 2
    assert comp.loc["分散", "effective_n"] > comp.loc["集中", "effective_n"]
    bundle = {
        "diagnostics": m.diagnostics(),
        "comparison": comp,
        "reports": reports,
        "corr": m.corr,
        "frontier": m.efficient_frontier(n_samples=200, n_points=10),
        "stress": m.stress_test({"A": 0.5, "B": 0.5}),
        "monte_carlo": m.monte_carlo({"A": 0.5, "B": 0.5}, n_sim=200, horizon=5),
    }
    html = build_dashboard(bundle)
    assert "<!DOCTYPE html>" in html
    assert "chart-frontier" in html
    assert "2024" in html  # as_of 出现在页头
