"""多资产统计预测回归测试（合成数据，不依赖网络）。"""

import numpy as np
import pandas as pd
import pytest

import pa_mcp.risklab.forecast as fc
from pa_mcp.risklab import (
    MultiAssetForecaster,
    build_forecast_dashboard,
    classify_symbol,
)


@pytest.fixture
def returns():
    rng = np.random.default_rng(31)
    n = 420
    dates = pd.bdate_range("2024-01-01", periods=n)
    return pd.DataFrame({
        "600519": 0.0003 + rng.normal(0, 0.012, n),
        "510300": 0.0002 + rng.normal(0, 0.010, n),
        "OF110022": 0.0002 + rng.normal(0, 0.006, n),
    }, index=[str(d)[:10] for d in dates])


def test_classify_symbol():
    assert classify_symbol("600519") == "stock"
    assert classify_symbol("510300") == "etf"
    assert classify_symbol("159915") == "etf"
    assert classify_symbol("110022", is_fund=True) == "otc_fund"
    assert classify_symbol("OF110022") == "otc_fund"
    assert classify_symbol("sh000001") == "index"


def test_fund_return_is_lagged_one_bday(monkeypatch):
    dates = pd.bdate_range("2025-01-01", periods=8)
    nav = pd.DataFrame({
        "净值日期": dates,
        "单位净值": [1.0, 1.01, 1.02, 1.01, 1.03, 1.04, 1.05, 1.06],
    })
    monkeypatch.setattr(fc, "fetch_fund_nav", lambda code, **kw: nav)
    r, info = fc._fund_return_series("110022", lookback=250)
    assert info.lagged is True
    # 第一个原始收益对应第二个净值日(01-02)，后移一个交易日应落在第三个净值日(01-03)
    assert str(r.index[0])[:10] == str(dates[2])[:10]


def test_garch_variance_positive_and_stationary(returns):
    g = fc.fit_garch(returns["600519"].to_numpy())
    assert np.all(g["variance"] > 0)
    assert 0 <= g["alpha"] < 1 and 0 <= g["beta"] < 1
    assert g["alpha"] + g["beta"] < 1


def test_predict_quantile_order_and_nonnegative_var(returns):
    m = MultiAssetForecaster(returns, lookback=150)
    res, params = m.predict("600519", horizon=20, n_sim=3000)
    assert res.q05 <= res.q50 <= res.q95
    assert res.var95 >= 0 and res.cvar95 >= res.var95
    assert 0 <= res.prob_up_raw <= 1
    assert 0 <= res.prob_up_calibrated <= 1
    assert params["garch_alpha"] >= 0


def test_validation_is_walkforward_and_no_lookahead(returns, monkeypatch):
    m = MultiAssetForecaster(returns, lookback=100)
    seen = []
    original = m._fit

    def spy(window):
        seen.append(len(window))
        return original(window)

    monkeypatch.setattr(m, "_fit", spy)
    v = m.validate(horizons=(5,), step=50)
    assert 5 in v
    assert all(n == 100 for n in seen[:10])  # 每次只用固定长度的历史窗口
    assert 0 <= v[5].direction_hit_rate <= 1
    assert 0 <= v[5].coverage_95 <= 1
    assert v[5].brier_score > 0
    assert v[5].n_predictions > 0
    assert v[5].interval_scale >= 1.0
    assert len(v[5].calibration_curve) > 0


def test_portfolio_forecast_shares_and_quantiles(returns):
    m = MultiAssetForecaster(returns, lookback=150)
    pf, cov = m.portfolio_forecast({"600519": 0.5, "510300": 0.5}, horizon=20, n_sim=2000)
    assert pf["q05"] <= pf["q50"] <= pf["q95"]
    assert pf["var95"] >= 0
    assert abs(sum(pf["weights"].values()) - 1.0) < 1e-10
    assert cov.shape == (3, 3)


def test_dashboard_renders(returns):
    m = MultiAssetForecaster(returns, lookback=120)
    v = m.validate(horizons=(5, 20), step=40)
    cal = {h: getattr(x, "_calibration_map", {}) for h, x in v.items()}
    results = {
        h: {s: m.predict(s, horizon=h, n_sim=500, calibration=cal)[0] for s in returns.columns}
        for h in (5, 20)
    }
    portfolio = {h: m.portfolio_forecast(
        {s: 1 / len(returns.columns) for s in returns.columns}, horizon=h, n_sim=1000
    )[0] for h in (5, 20)}
    infos = [
        fc.AssetInfo(s, fc.classify_symbol(s), "synthetic", observations=len(returns))
        for s in returns.columns
    ]
    html = build_forecast_dashboard({
        "diagnostics": {"as_of": returns.index[-1]},
        "results": results, "validation": v, "infos": infos, "portfolio": portfolio,
    })
    assert "<!DOCTYPE html>" in html
    assert "forecast-calib" in html
    assert "T+1" in html
