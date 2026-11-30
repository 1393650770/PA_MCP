"""投资组合风险预测实验模块（risklab）。

纯 numpy / pandas / plotly 实现，不引入 scipy / sklearn / cvxpy。
对外主要入口：
    from pa_mcp.risklab import load_returns, PortfolioRiskModel, build_dashboard
"""

from .data import ReturnPanel, load_returns, sector_map
from .estimation import expected_returns, covariance, correlation_matrix
from .model import (
    RiskReport,
    OptimizationResult,
    PortfolioRiskModel,
)
from .viz import build_dashboard
from .compound import CompoundingEngine, CompoundConfig, CompoundResult
from .compound_viz import build_compound_dashboard
from .decisions import DecisionImpact, DecisionSimulator, FinancialDecision
from .decision_viz import build_decision_dashboard
from .forecast_viz import build_forecast_dashboard
from .lifecycle import FinancialEvent, LifeCycleConfig, LifeCycleResult, LifeCycleSimulator
from .lifecycle_viz import build_lifecycle_dashboard
from .forecast import (
    AssetInfo,
    ForecastResult,
    MultiAssetForecaster,
    ValidationResult,
    classify_symbol,
    fetch_fund_nav,
    load_multiasset_panel,
)

__all__ = [
    "ReturnPanel",
    "load_returns",
    "sector_map",
    "expected_returns",
    "covariance",
    "correlation_matrix",
    "PortfolioRiskModel",
    "RiskReport",
    "OptimizationResult",
    "build_dashboard",
    "CompoundingEngine",
    "CompoundConfig",
    "CompoundResult",
    "build_compound_dashboard",
    "FinancialDecision",
    "DecisionSimulator",
    "DecisionImpact",
    "build_decision_dashboard",
    "AssetInfo",
    "ForecastResult",
    "MultiAssetForecaster",
    "ValidationResult",
    "classify_symbol",
    "fetch_fund_nav",
    "load_multiasset_panel",
    "build_forecast_dashboard",
    "FinancialEvent",
    "LifeCycleConfig",
    "LifeCycleResult",
    "LifeCycleSimulator",
    "build_lifecycle_dashboard",
]
