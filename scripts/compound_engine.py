"""复利引擎端到端 CLI：walk-forward 仓位决策 -> 资金曲线 -> 自包含 HTML。

用法：
    ./venv/Scripts/python.exe scripts/compound_engine.py
    ./venv/Scripts/python.exe scripts/compound_engine.py \
        --symbols "600519,510300,518880" --rule fractional_kelly \
        --lookback 250 --rebalance 21 --kelly-fraction 0.3

本脚本只做离线回测与可视化，不连接任何下单通道。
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
    CompoundingEngine,
    CompoundConfig,
    build_compound_dashboard,
    load_returns,
)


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
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def main() -> int:
    ap = argparse.ArgumentParser(description="投资组合复利引擎（样本外 walk-forward）")
    ap.add_argument("--symbols", default="600519,000001,510300,518880,512800,515180")
    ap.add_argument("--lookback", type=int, default=250, help="估计窗口交易日数")
    ap.add_argument("--rebalance", type=int, default=21, help="再平衡间隔；0=不再平衡")
    ap.add_argument("--rule", default="risk_parity",
                    choices=["fixed", "fractional_kelly", "kelly", "risk_parity", "target_vol"])
    ap.add_argument("--kelly-fraction", type=float, default=0.30)
    ap.add_argument("--mu-shrink", type=float, default=0.50)
    ap.add_argument("--target-vol", type=float, default=0.15)
    ap.add_argument("--max-weight", type=float, default=0.25)
    ap.add_argument("--fee-bps", type=float, default=10.0)
    ap.add_argument("--capital", type=float, default=100_000.0)
    ap.add_argument("--no-exposure-control", action="store_true")
    ap.add_argument("--cov-method", default="ledoit_wolf",
                    choices=["sample", "ewma", "ledoit_wolf", "oas"])
    ap.add_argument("--output", default=str(PROJECT_ROOT / "data/risklab/compound_engine_report.html"))
    ap.add_argument("--json-output", default=str(PROJECT_ROOT / "data/risklab/compound_engine_report.json"))
    args = ap.parse_args()

    symbols = [s.strip() for s in args.symbols.replace("，", ",").split(",") if s.strip()]
    panel = load_returns(symbols, lookback=max(args.lookback * 3, 700))
    print(f"[data] as_of={panel.as_of} rows={panel.n_obs} symbols={len(panel.symbols)}")

    cfg = CompoundConfig(
        rule=args.rule,
        initial_capital=args.capital,
        lookback=args.lookback,
        rebalance_every=args.rebalance,
        kelly_fraction=args.kelly_fraction,
        mu_shrink=args.mu_shrink,
        target_vol=args.target_vol,
        max_weight=args.max_weight,
        fee_bps=args.fee_bps,
        exposure_control=not args.no_exposure_control,
        cov_method=args.cov_method,
    )
    engine = CompoundingEngine(panel)

    rules = ["fixed", "fractional_kelly", "risk_parity", "target_vol"]
    comp, results = engine.compare_rules(rules, cfg=cfg)
    freq_comp, freq_results = engine.compare_frequencies(
        [1, 5, 21, 63, 0], cfg=cfg
    )
    primary = results[args.rule] if args.rule in results else results["risk_parity"]

    for name, res in results.items():
        m = res.metrics
        print(
            f"[rule] {name:<17} final={m['final_value']:>10,.0f} "
            f"geo={m['geometric_return_ann']:+.2%} drag={m['variance_drag']:.2%} "
            f"mdd={m['max_drawdown']:.2%}"
        )

    diagnostics = {
        "as_of": panel.as_of,
        "lookback": cfg.lookback,
        "symbols": panel.symbols,
        "observations": panel.n_obs,
        "walkforward_days": primary.metrics["observations"],
    }
    bundle = {
        "diagnostics": diagnostics,
        "comparison": comp,
        "results": results,
        "frequency": freq_comp,
        "frequency_results": freq_results,
        "primary": primary,
    }
    html = build_compound_dashboard(bundle)
    out_html = Path(args.output)
    out_json = Path(args.json_output)
    for p in (out_html, out_json):
        p.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")

    payload = {
        "as_of": panel.as_of,
        "config": _json_safe(cfg.to_dict()),
        "comparison": json.loads(comp.reset_index().to_json(orient="records")),
        "frequency": json.loads(freq_comp.reset_index().to_json(orient="records")),
        "results": {k: _json_safe(v.to_dict()) for k, v in results.items()},
        "primary": {
            "name": primary.name,
            "metrics": _json_safe(primary.metrics),
            "nav": {str(k): float(v) for k, v in primary.nav.items()},
            "exposure": {str(k): float(v) for k, v in primary.exposure.items()},
        },
        "html": str(out_html),
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[output] html={out_html}")
    print(f"[output] json={out_json}")
    print("[note] 离线回测，未连接任何下单通道")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
