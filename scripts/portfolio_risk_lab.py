"""组合风险预测端到端 CLI：本地库 -> 模型 -> 自包含 HTML 视图 + JSON 明细。

用法示例：
    ./venv/Scripts/python.exe scripts/portfolio_risk_lab.py --preset multi_asset
    ./venv/Scripts/python.exe scripts/portfolio_risk_lab.py \
        --symbols "600519,000001,510300,518880" \
        --portfolio '{"集中":{"600519":0.7,"000001":0.3},"等权":{}}'

注意：Windows 控制台为 GBK，本脚本不输出 emoji。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pa_mcp.data.store import DuckDBStore  # noqa: E402
from pa_mcp.risklab import (  # noqa: E402
    PortfolioRiskModel,
    build_dashboard,
    load_returns,
)
from pa_mcp.risklab.estimation import correlation_matrix  # noqa: E402

PRESETS: dict[str, dict[str, dict[str, float]]] = {
    "blue_chip": {
        "集中蓝筹": {"600519": 0.45, "300750": 0.35, "002594": 0.20},
        "银行防御": {"601318": 0.25, "600036": 0.25, "601988": 0.25, "000001": 0.25},
        "分散蓝筹": {
            "600519": 0.10, "000858": 0.10, "300750": 0.10, "002594": 0.10,
            "601318": 0.10, "600036": 0.10, "601988": 0.10, "000001": 0.10,
            "600900": 0.10, "601857": 0.10,
        },
    },
    "multi_asset": {
        "全股票集中": {"600519": 0.35, "300750": 0.35, "002594": 0.30},
        "股债ETF均衡": {"510300": 0.35, "512800": 0.25, "518880": 0.25, "515180": 0.15},
        "跨资产分散": {
            "510300": 0.20, "512800": 0.15, "512820": 0.10,
            "518880": 0.20, "159934": 0.15, "515180": 0.20,
        },
    },
    "etf": {
        "宽基集中": {"510300": 0.70, "515300": 0.30},
        "行业集中": {"512800": 0.50, "512820": 0.50},
        "跨资产ETF": {"510300": 0.30, "518880": 0.25, "159937": 0.25, "515180": 0.20},
    },
}


def _parse_portfolio(raw: str | None, symbols: list[str]) -> dict[str, dict[str, float]]:
    if not raw:
        return {"等权组合": {s: 1.0 / len(symbols) for s in symbols}}
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError("--portfolio 必须是 JSON 对象")
    out: dict[str, dict[str, float]] = {}
    for name, w in obj.items():
        if isinstance(w, dict):
            out[str(name)] = {str(k): float(v) for k, v in w.items()}
        elif isinstance(w, (int, float)):
            # 数字表示等权组合使用该名称
            out[str(name)] = {}
        else:
            raise ValueError(f"组合 {name} 的权重格式不支持")
    return out


def _benchmark_returns(store: DuckDBStore, symbol: str | None) -> pd.Series | None:
    if not symbol:
        return None
    df = store.query_df(
        "SELECT CAST(date AS VARCHAR) AS d, close FROM index_daily "
        "WHERE symbol = ? ORDER BY d",
        [symbol],
    )
    if df.empty:
        return None
    s = df.set_index("d")["close"].astype(float).sort_index()
    return s.pct_change().dropna()


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return str(obj)
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def main() -> int:
    ap = argparse.ArgumentParser(description="投资组合风险预测与可视化")
    ap.add_argument("--preset", choices=list(PRESETS), help="内置组合方案")
    ap.add_argument("--symbols", help="逗号分隔的标的；指定 preset 时可省略")
    ap.add_argument("--portfolio", help="组合权重 JSON，如 '{\"A\":{\"600519\":0.6}}'")
    ap.add_argument("--lookback", type=int, default=500, help="回看交易日数")
    ap.add_argument("--cov-method", default="ledoit_wolf",
                    choices=["sample", "ewma", "ledoit_wolf", "oas"])
    ap.add_argument("--mu-method", default="hist", choices=["hist", "ewma"])
    ap.add_argument("--rf", type=float, default=0.02, help="年化无风险利率")
    ap.add_argument("--benchmark", default="sh000001", help="基准指数代码，空字符串表示不用")
    ap.add_argument("--frontier-samples", type=int, default=4000)
    ap.add_argument("--mc-sims", type=int, default=10000)
    ap.add_argument("--mc-horizon", type=int, default=20)
    ap.add_argument("--output", default=str(PROJECT_ROOT / "data/risklab/portfolio_risk_report.html"))
    ap.add_argument("--json-output", default=str(PROJECT_ROOT / "data/risklab/portfolio_risk_report.json"))
    args = ap.parse_args()

    preset = PRESETS.get(args.preset or "", {})
    raw_symbols = args.symbols
    if not raw_symbols and preset:
        raw_symbols = ",".join(
            sorted({s for w in preset.values() for s in w})
        )
    if not raw_symbols:
        raw_symbols = "600519,000001,601318,000858,600036,300750,002594,510300,518880,513100"
    symbols = [s.strip() for s in raw_symbols.replace("，", ",").split(",") if s.strip()]

    store = DuckDBStore()
    panel = load_returns(symbols, lookback=args.lookback, store=store)
    print(f"[data] as_of={panel.as_of} rows={panel.n_obs} symbols={len(panel.symbols)}")
    if panel.dropped:
        print(f"[data] dropped={panel.dropped}")

    bm = _benchmark_returns(store, args.benchmark or None)
    model = PortfolioRiskModel(
        panel,
        cov_method=args.cov_method,
        mu_method=args.mu_method,
        rf_ann=args.rf,
        benchmark=bm,
    )

    portfolios = _parse_portfolio(args.portfolio, panel.symbols)
    if preset:
        # preset 中的组合优先；额外补一个等权基线用于对比。
        merged = dict(preset)
        merged.setdefault("等权基线", {})
        portfolios = merged

    # 过滤掉不在面板中的标的，避免权重被静默丢弃后组合为空。
    for name, w in list(portfolios.items()):
        if not w:
            portfolios[name] = {s: 1.0 / len(panel.symbols) for s in panel.symbols}
        valid = {s: v for s, v in w.items() if s in panel.symbols}
        if not valid:
            portfolios.pop(name)
    if not portfolios:
        raise ValueError("没有可用组合")

    comp, reports = model.compare(portfolios)
    primary_name = next(iter(reports))
    primary = reports[primary_name]
    print(f"[model] primary={primary_name} vol={primary.metrics['volatility_ann']:.2%} "
          f"VaR95={primary.metrics['var_95_hist']:.2%} CVaR95={primary.metrics['cvar_95']:.2%}")

    optimizations: dict[str, object] = {}
    for obj in ("min_variance", "risk_parity", "hrp"):
        opt = model.optimize(obj, max_weight=0.4)
        optimizations[obj] = opt
        rep = model.analyze(opt.weights, name=f"优化-{obj}")
        reports[rep.name] = rep
        extra = {"组合": rep.name}
        extra.update(rep.metrics)
        extra["风险贡献Top1"] = rep.contributions["pct"].idxmax()
        comp.loc[rep.name] = pd.Series(extra)

    frontier = model.efficient_frontier(
        n_samples=args.frontier_samples, n_points=25, max_weight=0.4
    )
    stress = model.stress_test(
        primary.weights, horizon=5, top_n=5,
        shocks={"market": -0.10, "market_5pct": -0.05},
    )
    mc = model.monte_carlo(
        primary.weights, n_sim=args.mc_sims, horizon=args.mc_horizon, method="bootstrap"
    )

    bundle = {
        "diagnostics": model.diagnostics(),
        "comparison": comp,
        "reports": reports,
        "corr": model.corr,
        "frontier": frontier,
        "stress": stress,
        "monte_carlo": mc,
        "optimizations": optimizations,
    }
    html = build_dashboard(bundle)

    out_html = Path(args.output)
    out_json = Path(args.json_output)
    for p in (out_html, out_json):
        p.parent.mkdir(parents=True, exist_ok=True)

    out_html.write_text(html, encoding="utf-8")
    payload = {
        "as_of": panel.as_of,
        "diagnostics": _json_safe(model.diagnostics()),
        "comparison": json.loads(comp.reset_index().to_json(orient="records")),
        "reports": {k: _json_safe(v.to_dict()) for k, v in reports.items()},
        "frontier": {
            "frontier": json.loads(frontier["frontier"].to_json(orient="records")),
            "analytic": json.loads(frontier["analytic"].to_json(orient="records")),
            "max_sharpe_point": frontier["max_sharpe_point"],
        },
        "stress": _json_safe(stress),
        "monte_carlo": _json_safe({k: v for k, v in mc.items() if k != "terminal_returns"}),
        "html": str(out_html),
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[output] html={out_html}")
    print(f"[output] json={out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
