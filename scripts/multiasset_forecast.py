"""多资产统计预测 CLI：股票 + 场内 ETF + 场外基金。

用法：
    ./venv/Scripts/python.exe scripts/multiasset_forecast.py
    ./venv/Scripts/python.exe scripts/multiasset_forecast.py \
        --stocks "601728,002415,510300,518880" --funds "110022,161725" \
        --horizons 1,5,20,60 --weights '{"601728":0.3,"OF110022":0.3,"510300":0.4}'

输出统计条件分布，不预测具体点位；不连接下单通道。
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

from pa_mcp.risklab import (  # noqa: E402
    MultiAssetForecaster,
    build_forecast_dashboard,
    load_multiasset_panel,
)


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def main() -> int:
    ap = argparse.ArgumentParser(description="多资产统计预测（股票/ETF/场外基金）")
    ap.add_argument("--stocks", default="601728,002415,510300,518880")
    ap.add_argument("--funds", default="110022")
    ap.add_argument("--lookback", type=int, default=250, help="估计窗口")
    ap.add_argument("--panel-lookback", type=int, default=400, help="拉取行情天数")
    ap.add_argument("--horizons", default="1,5,20,60")
    ap.add_argument("--weights", help="组合权重 JSON；不传则对纳入资产等权")
    ap.add_argument("--sims", type=int, default=5000)
    ap.add_argument("--output", default=str(PROJECT_ROOT / "data/risklab/multiasset_forecast.html"))
    ap.add_argument("--json-output", default=str(PROJECT_ROOT / "data/risklab/multiasset_forecast.json"))
    args = ap.parse_args()

    horizons = tuple(int(x) for x in args.horizons.split(",") if x.strip())
    returns, infos = load_multiasset_panel(
        stock_symbols=args.stocks, fund_codes=args.funds,
        lookback=args.panel_lookback,
    )
    included = [i.symbol for i in infos if i.included]
    print(f"[data] as_of={returns.index[-1]} rows={len(returns)} assets={len(included)}")
    for i in infos:
        if not i.included:
            print(f"[data] excluded {i.symbol}: {i.note[:70]}")

    model = MultiAssetForecaster(
        returns, infos, lookback=args.lookback,
    )
    validation = model.validate(horizons=horizons, step=max(5, min(horizons)))
    calibration = {
        h: getattr(v, "_calibration_map", {}) for h, v in validation.items()
    }
    for h, v in sorted(validation.items()):
        print(f"[valid] {h:>2}d hit={v.direction_hit_rate:.1%} brier={v.brier_score:.3f} "
              f"coverage={v.coverage_95:.1%} n={v.n_predictions}")

    results: dict[int, dict] = {}
    for h in horizons:
        results[h] = {}
        for s in included:
            res, _ = model.predict(s, horizon=h, n_sim=args.sims, calibration=calibration)
            results[h][s] = res

    if args.weights:
        weights = json.loads(args.weights)
    else:
        weights = {s: 1.0 / len(included) for s in included}
    portfolio: dict[int, dict] = {}
    for h in horizons:
        pf, _ = model.portfolio_forecast(weights, horizon=h, n_sim=max(args.sims, 10000))
        portfolio[h] = pf
        print(f"[forecast] {h:>2}d median={pf['q50']:+.2%} "
              f"interval=[{pf['q05']:+.2%}, {pf['q95']:+.2%}] "
              f"VaR95={pf['var95']:.2%}")

    diagnostics = {
        "as_of": returns.index[-1],
        "symbols": included,
        "observations": len(returns),
        "start": returns.index[0],
        "lookback": args.lookback,
    }
    html = build_forecast_dashboard({
        "diagnostics": diagnostics,
        "results": results,
        "validation": validation,
        "infos": infos,
        "portfolio": portfolio,
    })
    out_html = Path(args.output)
    out_json = Path(args.json_output)
    for p in (out_html, out_json):
        p.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")

    payload = {
        "as_of": returns.index[-1],
        "diagnostics": diagnostics,
        "assets": [i.to_dict() for i in infos],
        "validation": {str(h): v.to_dict() for h, v in validation.items()},
        "forecasts": {str(h): {s: r.to_dict() for s, r in items.items()} for h, items in results.items()},
        "portfolio": {str(h): _json_safe(v) for h, v in portfolio.items()},
        "html": str(out_html),
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[output] html={out_html}")
    print(f"[output] json={out_json}")
    print("[note] 统计条件分布预测，非涨跌承诺；未连接下单通道")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
